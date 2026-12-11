"""Select a graph-prior weight across independent distillation lineages and replay one locked model."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from large_graph_opt.mag_opt import calibration as cal, refine, selftrain as kd, train


WEIGHTS = cal.WEIGHTS


def protocol(cfg):
    settings = {k: v for k, v in cfg.items() if k != "seed"}
    if "distillation" in settings:
        settings["distillation"] = {k: v for k, v in settings["distillation"].items()
                                    if k not in ("teacher_fingerprints", "audit_sha256", "teacher_lock_sha256")}
    return settings


def lineage(args, path, feat, data, ids):
    graph, records, active = {}, {}, set()
    code = {1: train.digest(Path(kd.__file__)), 2: train.digest(Path(refine.__file__))}

    def visit(run):
        run = run.resolve(strict=True)
        if run in active:
            raise ValueError("Cycle in distillation lineage")
        if run in records:
            return records[run]
        active.add(run)
        cfg = train.read_json(run / "config.json")
        identity = train.read_json(run / "inputs.json")
        files = train.fingerprints(run)
        result = train.read_json(run / "result.json")
        ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if (identity != kd.current_identity(args, feat, cfg) or cfg["spectrum"] != "learned"
                or cfg != ckpt["config"] or result["seed"] != cfg["seed"] or ckpt["epoch"] != result["epoch_best"]
                or result["validation_hits"] != ckpt["valid"]["hits"] or ckpt["valid"]["count"] != result["validation_count"]
                or result["train_count"] != data["splits"]["train"]["count"]
                or result["validation_count"] != data["splits"]["valid"]["count"]):
            raise ValueError(f"Model source, feature identity, checkpoint or split differs at {run}")
        del ckpt
        ancestors, parents, generation = {}, [], 0
        dist = cfg.get("distillation")
        if dist is not None:
            for ref in dist["teacher_fingerprints"]:
                parent_run = refine.find_parent(args.lineage_root, run.parent, ref["run"])
                p, upstream = visit(parent_run)
                if (ref["files"], ref["seed"]) != (p["files"], p["seed"]):
                    raise ValueError(f"Parent fingerprint mismatch at {run}")
                parents.append(p)
                ancestors.update(upstream)
            if len(parents) != 2:
                raise ValueError(f"Expected two parents at {run}")
            refine.check_pair(*parents)
            generation = parents[0]["generation"] + 1
            script = code[min(generation, 2)]
            if (dist.get("generation", 1) != generation or dist["script_sha256"] != script
                    or dist["audit_sha256"] != train.digest(run / "pseudo_audit.json")
                    or parents[0]["inputs"] != identity
                    or (generation > 1 and dist.get("selftrain_sha256") != code[1])):
                raise ValueError(f"Distillation code, generation or audit changed at {run}")
            audit = train.read_json(run / "pseudo_audit.json")
            refine.audit_check(audit, dist, result, ids, ancestors)
            if generation > 1 and (audit["generation"], audit["selftrain_sha256"], audit["refine_sha256"],
                                   audit["train_labels_sha256"]) != (generation, code[1], script,
                                                                    data["splits"]["train"]["labels_sha256"]):
                raise ValueError(f"Refinement evidence differs at {run}")
        key = files["best.pt"]
        if key in graph:
            raise ValueError(f"Duplicate checkpoint copied under two ancestor paths at {run}")
        rec = dict(run=run.name, config=cfg, inputs=identity, seed=cfg["seed"], files=files,
                   best_epoch=result["epoch_best"], generation=generation)
        node = dict(run=run.name, seed=cfg["seed"], generation=generation, files=files,
                    parents=[p["files"]["best.pt"] for p in parents], pseudo_audit_sha256=dist["audit_sha256"] if dist else None,
                    script_sha256=dist["script_sha256"] if dist else identity["trainer_sha256"])
        ancestors[key] = node
        graph[key] = (node, protocol(cfg))
        records[run] = rec, ancestors
        active.remove(run)
        return records[run]

    final, ancestors = visit(path)
    if final["generation"] < 1:
        raise ValueError("Expected a distilled final student")
    # DFS order is fixed by teacher-a/teacher-b. Backreferences distinguish
    # a shared ancestor within one pipeline from newly trained grandparents.
    indices, signature = {}, []
    def index(key):
        if key not in indices:
            indices[key] = pos = len(signature)
            signature.append(None)
            node, settings = graph[key]
            signature[pos] = dict(settings=settings, parents=[index(p) for p in node["parents"]])
        return indices[key]
    index(final["files"]["best.pt"])
    return final, ancestors, signature


def load_context(args):
    data, feat = train.read_metadata(args)
    train_ids = train.load_split(args, "train", data, torch.device("cpu"))[0].numpy()
    mask = np.ones(data["num_nodes_by_type"]["paper"], dtype=bool)
    mask[train_ids] = False
    others = np.flatnonzero(mask)
    ids = len(others), refine.raw_ids_sha(train_ids), refine.raw_ids_sha(others)
    valid = train.load_split(args, "valid", data, torch.device("cpu"))
    return data, feat, ids, tuple(x.numpy() for x in valid)


def validate(args, calibration_dir, context):
    data, feat, ids, (val_rows, y) = context
    path = calibration_dir / "validation.json"
    record = train.read_json(path)
    run = refine.find_parent(args.lineage_root, args.lineage_root, record["run"])
    cfg = train.read_json(run / "config.json")
    effective = SimpleNamespace(**{**vars(args), "run": run})
    prior, identity = cal.inputs(effective, data, cfg)
    final, graph, signature = lineage(args, run, feat, data, ids)
    if (any(record[k] != v for k, v in identity.items()) or record["files"] != final["files"]
            or record["weights"] != list(WEIGHTS) or record["model_settings"] != {k: v for k, v in cfg.items() if k != "seed"}
            or record["validation_ids_sha256"] != data["splits"]["valid"]["ids_sha256"]
            or record["feature_metadata_sha256"] != train.digest(args.features / "metadata.json")
            or (record["seed"], record["epoch"], record["count"]) != (cfg["seed"], final["best_epoch"], len(y))):
        raise ValueError("Calibration source, split, prior or model differs from the independently verified run")
    logits = train.open_array(calibration_dir, "valid_logits.npy", record["valid_logits_sha256"])
    raw = np.load(run / "valid_predictions.npy", allow_pickle=False)
    if logits.shape != (len(y), data["num_classes"]) or logits.dtype != np.float32:
        raise ValueError("Unexpected validation logits")
    hits = np.zeros(len(WEIGHTS), dtype=np.int64)
    for i in range(0, len(y), 2048):
        sl = slice(i, min(len(y), i + 2048))
        counts, predictions, _ = cal.score(logits[sl], prior[val_rows[sl]], y[sl], WEIGHTS)
        if not np.array_equal(predictions[0], raw[sl]):
            raise ValueError("Saved logits differ from frozen validation predictions")
        hits += counts
    if hits.tolist() != record["hits"]:
        raise ValueError("Validation hits failed independent replay against official labels")
    entry = dict(run=run.name, seed=cfg["seed"], generation=final["generation"], lineage=graph,
                 root_seeds=sorted(n["seed"] for n in graph.values() if n["generation"] == 0),
                 checkpoint_sha256=final["files"]["best.pt"], validation_sha256=train.digest(path),
                 valid_logits_sha256=record["valid_logits_sha256"], epoch=record["epoch"], hits=hits.tolist(),
                 count=len(y), prior_sha256=identity["prior_sha256"],
                 feature_metadata_sha256=record["feature_metadata_sha256"])
    return entry, signature, prior, run


def choose(entries, signatures):
    if len(entries) != 3 or len({e["seed"] for e in entries}) != 3:
        raise ValueError("Expected three final students with distinct seeds")
    roots, ancestors = set(), set()
    for e, signature in zip(entries, signatures):
        if (signature != signatures[0] or e["generation"] != entries[0]["generation"]
                or e["feature_metadata_sha256"] != entries[0]["feature_metadata_sha256"]
                or e["prior_sha256"] != entries[0]["prior_sha256"] or e["count"] != entries[0]["count"]):
            raise ValueError("Topology, optimization, data or prior differs between independent pipelines")
        root_set = set(e["root_seeds"])
        if len(root_set) != 2 or roots & root_set or ancestors.intersection(e["lineage"]):
            raise ValueError("Pipelines require disjoint pairs of starting teacher seeds and disjoint model ancestry")
        roots.update(root_set)
        ancestors.update(e["lineage"])
    total = np.sum([e["hits"] for e in entries], axis=0)
    return total.tolist(), WEIGHTS[int(np.argmax(total))]


def pooled_lock(args):
    context = load_context(args)
    entries, protocols = [], []
    for directory in args.calibrations:
        entry, signature, _, _ = validate(args, directory, context)
        entry["calibration"] = os.path.relpath(directory.resolve(), args.out.resolve().parent)
        entries.append(entry)
        protocols.append(signature)
    counts, pooled = choose(entries, protocols)
    weight, external = pooled, None
    if args.weight_lock:
        ref = train.read_json(args.weight_lock)
        if (ref["weights"] != list(WEIGHTS) or ref["winner_weight"] != WEIGHTS[int(np.argmax(ref["total_hits"]))]
                or not ref["checkpoints"]):
            raise ValueError("Fixed weight source must be a validation-selected calibration lock")
        weight, external = ref["winner_weight"], train.digest(args.weight_lock)
    if args.fixed_weight is not None and args.fixed_weight != weight:
        raise ValueError("Declared fixed weight differs from the validation-selected value")
    # Validate the actual feature bytes once for all three immutable runs.
    data, feat, _, _ = context
    for token in protocols[0][0]["settings"]["tokens"]:
        name = token + ".npy"
        train.open_array(args.features, name, feat["sha256"][name])
    train.open_array(args.features, "cheb.npy", feat["sha256"]["cheb.npy"])
    result = dict(weights=list(WEIGHTS), winner_weight=weight, pooled_best_weight=pooled, total_hits=counts,
                  total_count=sum(e["count"] for e in entries), seeds=[e["seed"] for e in entries],
                  source_weight_lock_sha256=external, cache_metadata_sha256=train.digest(args.cache / "metadata.json"),
                  lineage_calibration_sha256=train.digest(Path(__file__)), checkpoints=entries,
                  protocol=protocols[0], selection="Largest pooled validation hit count, smallest weight on ties"
                  if external is None else "Fixed weight from a previous validation lock")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("winner_weight", "pooled_best_weight", "total_hits", "seeds")}), flush=True)


def test(args):
    if args.out.exists():
        raise FileExistsError(f"Replay needs a fresh output directory: {args.out}")
    lock = train.read_json(args.lock)
    entries = lock["checkpoints"]
    counts, best = choose(entries, [lock["protocol"]] * len(entries))
    if (lock["lineage_calibration_sha256"] != train.digest(Path(__file__)) or lock["weights"] != list(WEIGHTS)
            or counts != lock["total_hits"] or best != lock["pooled_best_weight"]
            or lock["winner_weight"] not in WEIGHTS or lock["seeds"] != [e["seed"] for e in entries]
            or lock["total_count"] != sum(e["count"] for e in entries)
            or (lock["source_weight_lock_sha256"] is None and lock["winner_weight"] != best)):
        raise ValueError("Invalid pooled validation selection lock")
    if lock["source_weight_lock_sha256"] is not None:
        if (args.weight_lock is None or train.digest(args.weight_lock) != lock["source_weight_lock_sha256"]
                or train.read_json(args.weight_lock)["winner_weight"] != lock["winner_weight"]):
            raise ValueError("Replay requires the frozen source --weight-lock")
    context = load_context(args)
    entry, signature, prior, run = validate(args, args.calibration, context)
    matches = [e for e in entries if e["validation_sha256"] == entry["validation_sha256"]]
    if (len(matches) != 1 or signature != lock["protocol"] or any(matches[0][k] != v for k, v in entry.items())
            or train.digest(args.cache / "metadata.json") != lock["cache_metadata_sha256"]):
        raise ValueError("Replayed student, lineage, dataset or validation differs from the pooled lock")
    data, feat, _, _ = context
    cfg = train.read_json(run / "config.json")
    device = train.device_setup(args.device, cfg["seed"])
    tables = train.load_tables(args, cfg, data, feat, device)
    net = train.build(cfg, data, feat, device)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval()
    weight = lock["winner_weight"]
    valid_set = train.load_split(args, "valid", data, device)
    hits, preds, _ = cal.replay(net, tables, valid_set, cfg, prior, [0., weight])
    if (not np.array_equal(preds[0], np.load(run / "valid_predictions.npy", allow_pickle=False))
            or hits != [entry["hits"][0], entry["hits"][WEIGHTS.index(weight)]]):
        raise ValueError("Locked model or mixture validation replay failed")
    test_set = train.load_split(args, "test", data, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=args.out.name + "-", dir=args.out.parent) as temp:
        stage = Path(temp) / "replay"
        stage.mkdir()
        logits = stage / "test_logits.npy"
        counts, predictions, empty = cal.replay(net, tables, test_set, cfg, prior, [weight], save_logits=logits)
        path = stage / "test_predictions.npy"
        train.save_predictions(path, torch.from_numpy(predictions[0]))
        n = len(test_set[0])
        result = dict(run=entry["run"], seed=entry["seed"], epoch=entry["epoch"], root_seeds=entry["root_seeds"],
                      generation=entry["generation"], winner_weight=weight, hits=counts[0], count=n, accuracy=counts[0]/n,
                      no_prior_rows=empty, validation_replay=dict(hits=hits[1], count=entry["count"]),
                      validation_sha256=entry["validation_sha256"], checkpoint_sha256=entry["checkpoint_sha256"],
                      prior_sha256=entry["prior_sha256"], predictions_sha256=train.digest(path),
                      test_logits_sha256=train.digest(logits), lock_sha256=train.digest(args.lock))
        train.write_json(stage / "test.json", result)
        stage.rename(args.out)
    print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("pooled-lock", "test"):
        sub = commands.add_parser(action)
        for arg in ("cache", "features", "prior", "lineage-root", "out"):
            sub.add_argument("--" + arg, required=True, type=Path)
        sub.add_argument("--weight-lock", type=Path, help="Optional previous validation lock whose weight is frozen")
        if action == "pooled-lock":
            sub.add_argument("--calibrations", nargs=3, required=True, type=Path)
            sub.add_argument("--fixed-weight", type=float, help="Assert the chosen weight equals this value")
        else:
            sub.add_argument("--calibration", type=Path, required=True)
            sub.add_argument("--lock", type=Path, required=True)
            sub.add_argument("--device", default="npu:0")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    (pooled_lock if args.action == "pooled-lock" else test)(args)
