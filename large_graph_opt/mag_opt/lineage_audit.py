"""CPU audit of three independent MAG distillation families and their locked prior mixture."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from large_graph_opt.mag.audit import official_partitions, read, require, sha
from large_graph_opt.mag_opt.audit import GRID, calibration_hits, run_record, score


FILES = ("best.pt", "config.json", "result.json", "inputs.json", "valid_predictions.npy")


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def ids_hash(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64)).hexdigest()


def family(final, inputs, parts, train, n, stage):
    graph, visited, active = {}, {}, set()
    complement = np.flatnonzero(~np.isin(np.arange(n), train))
    source_ids, candidate_ids = ids_hash(train), ids_hash(complement)
    plan, numbering = [], {}

    def visit(path):
        path = path.resolve(strict=True)
        require(path not in active, f"Cycle in {path}")
        if path in visited:
            return visited[path]
        active.add(path)
        files = {name: sha(path / name) for name in FILES}
        key = files["best.pt"]
        cfg, fit = read(path / "config.json"), read(path / "result.json")
        require(read(path / "inputs.json") == inputs and fit["seed"] == cfg["seed"]
                and fit["train_count"] == len(train) and fit["validation_count"] == parts["valid"]["count"],
                f"Training configuration, graph or split changed at {path}")
        position = len(plan)
        numbering[key] = position
        plan.append(None)
        parent_keys, generation = [], 0
        dist = cfg.get("distillation")
        ancestors = {}
        settings = {k: v for k, v in cfg.items() if k != "seed"}
        if dist is not None:
            for parent in dist["teacher_fingerprints"]:
                name = parent["run"]
                require(name not in ("", ".", "..") and Path(name).name == name, f"Invalid parent in {path}")
                parent_dir = path.parent / name
                if not parent_dir.is_dir():
                    opts = [p for p in (stage / "runs").rglob(name) if (p / "config.json").is_file()]
                    require(len(opts) == 1, f"Cannot locate a unique ancestor {name}")
                    parent_dir = opts[0]
                pkey, parents_graph = visit(parent_dir)
                node = parents_graph[pkey]
                require(parent["files"] == node["files"] and parent["seed"] == node["seed"],
                        f"Frozen parent differs in {path}")
                ancestors.update(parents_graph)
                parent_keys.append(pkey)
            require(len(set(parent_keys)) == 2 and len(parent_keys) == 2, f"Need two distinct parents at {path}")
            a, b = [ancestors[p] for p in parent_keys]
            require(a["generation"] == b["generation"] and a["seed"] != b["seed"], "Invalid teacher pairing")
            generation = 1 + a["generation"]
            audit = read(path / "pseudo_audit.json")
            require(sha(path / "pseudo_audit.json") == dist["audit_sha256"]
                    and dist.get("generation", 1) == generation and audit["true_label_source"] == "y_train.npy"
                    and audit["training_ids_sha256"] == source_ids and audit["candidate_ids_sha256"] == candidate_ids
                    and audit["candidates"] == len(complement) and 0 < audit["accepted"] <= len(complement)
                    and audit["accepted"] == fit["pseudo_count"] and audit["confidence_threshold"] == dist["confidence"]
                    and audit["temperature"] == dist["temperature"] and audit["kd_weight"] == dist["weight"],
                    f"Invalid distillation or pseudo-label evidence at {path}")
            if generation >= 2:
                require(audit["teacher_lineage"] == ancestors and audit["train_labels_sha256"] ==
                        parts["train"]["labels_sha256"], f"Stored teacher ancestry differs at {path}")
            settings["distillation"] = {k: v for k, v in dist.items() if k not in
                                        ("teacher_fingerprints", "audit_sha256", "teacher_lock_sha256")}
        require(key not in graph, "Two run directories claim the same checkpoint")
        node = dict(run=path.name, seed=cfg["seed"], generation=generation, files=files, parents=parent_keys,
                    pseudo_audit_sha256=dist["audit_sha256"] if dist else None,
                    script_sha256=dist["script_sha256"] if dist else inputs["trainer_sha256"])
        graph[key] = node
        plan[position] = dict(settings=settings, parents=[numbering[k] for k in parent_keys])
        visited[path] = key, {**ancestors, key: node}
        active.remove(path)
        return visited[path]

    key, graph = visit(final)
    roots = sorted(node["seed"] for node in graph.values() if node["generation"] == 0)
    require(graph[key]["generation"] >= 1 and len(roots) == 2 and len(set(roots)) == len(roots),
            "Expected a distilled model with distinct supervised root seeds")
    return key, graph, roots, plan


def replay_test(logits, prior, ids, raw, deployed, weight):
    require(logits.shape == (len(ids), 349) and logits.dtype == np.float32 and
            raw.shape == deployed.shape == ids.shape and raw.dtype.kind in "iu" and deployed.dtype.kind in "iu",
            "Wrong test logits or prediction dimensions")
    empty_count = 0
    for i in range(0, len(ids), 2048):
        sl = slice(i, i + 2048)
        x = logits[sl]
        p = prior[ids[sl]].astype(np.float32)
        require(np.isfinite(x).all() and np.isfinite(p).all() and (p >= 0).all(), "Invalid test probabilities")
        plain = x.argmax(1)
        require(np.array_equal(raw[sl], plain), "Raw test predictions differ from replay logits")
        totals = p.sum(1, keepdims=True)
        missing = totals[:, 0] == 0
        empty_count += int(missing.sum())
        if weight == 0:
            pred = plain
        else:
            p /= np.where(missing[:, None], 1., totals)
            prob = np.exp(x - x.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            pred = ((1 - weight) * prob + weight * p).argmax(1)
            pred[missing] = plain[missing]
        require(np.array_equal(pred, deployed[sl]), "Deployed test predictions differ from the locked mixture")
    return empty_count


def verify_prior(path, official, meta_sha):
    meta = read(path.parent / "metadata.json")
    source = meta["input_sha256"]
    train = official["partitions"]["train"]
    digest = sha(path)
    require(meta["sha256"][path.name] == digest and meta["archive_sha256"] == official["source_sha256"]
            and source["metadata.json"] == meta_sha and source["train.npy"] == train["ids_sha256"]
            and source["y_train.npy"] == train["labels_sha256"] and meta["label_files_opened"] == ["y_train.npy"]
            and len(meta["folds"]) == 6 and {str(f["fold"]) for f in meta["folds"]} ==
            {"0", "1", "2", "3", "4", "nontrain"} and all(f["source_target_intersection"] == 0 for f in meta["folds"]),
            "Prior source or fold protocol differs")
    matrix = array(path)
    require(matrix.shape == (sum(s["count"] for s in official["partitions"].values()), 349)
            and matrix.dtype == np.float16, "Wrong prior dimensions or precision")
    return matrix, digest, sha(path.parent / "metadata.json")


def verify(args):
    stage = args.stage.resolve(strict=True)
    cache, lock_path = stage / args.cache, stage / args.lock
    lock = read(lock_path)
    lock_sha = sha(lock_path)
    official, targets = official_partitions(stage / args.zip, cache, read(cache / "metadata.json"))
    parts, meta_sha = official["partitions"], sha(cache / "metadata.json")
    prior, prior_sha, prior_meta_sha = verify_prior(stage / args.prior, official, meta_sha)
    train, valid, test_ids = (array(cache / (s + ".npy")) for s in ("train", "valid", "test"))
    runs = {(stage / p).resolve() for p in args.runs}
    calibrated = {}
    for p in args.calibrations:
        folder = (stage / p).resolve()
        report = read(folder / "test.json")
        require(report["seed"] not in calibrated, "Duplicate calibrated seed")
        calibrated[report["seed"]] = folder, report
    entries = {e["seed"]: e for e in lock["checkpoints"]}
    require(len(runs) == len(entries) == len(lock["checkpoints"]) == len(calibrated) == 3
            and set(entries) == set(calibrated) and list(entries) == lock["seeds"] and lock["weights"] == GRID,
            "Expected exactly three locked seeds and the prespecified mixture grid")
    require(lock["cache_metadata_sha256"] == meta_sha and lock["lineage_calibration_sha256"] ==
            sha(Path(__file__).with_name("lineage_calibration.py")), "Wrong locked calibration code or dataset")
    rows, used_roots, used_nodes, plans, identities, seeds = [], set(), set(), [], [], set()
    raw_lock = [(stage / args.raw_lock)] if args.raw_lock else None
    deployed_weight = lock["winner_weight"]
    require(deployed_weight in GRID, "Deployed weight outside prespecified grid")
    for run in sorted(runs):
        raw, raw_correct, inputs = run_record(run, targets, parts, meta_sha, raw_lock)
        seed = raw["seed"]
        require(seed in entries and seed not in seeds, "Missing or duplicated raw test seed")
        seeds.add(seed)
        entry = entries[seed]
        key, graph, roots, plan = family(run, inputs, parts, train, len(prior), stage)
        require(not used_roots.intersection(roots) and not used_nodes.intersection(graph),
                "Supervised root seeds or trained checkpoints overlap across independent families")
        used_roots.update(roots)
        used_nodes.update(graph)
        plans.append(plan)
        identities.append(inputs)
        require(entry["run"] == run.name and key == entry["checkpoint_sha256"] == raw["checkpoint_sha256"]
                and entry["root_seeds"] == roots and entry["generation"] == graph[key]["generation"]
                and entry["lineage"] == graph, f"Lock lineage differs for {run}")
        vf = (lock_path.parent / entry["calibration"]).resolve(strict=True)
        val = read(vf / "validation.json")
        val_sha = sha(vf / "validation.json")
        valid_logits_sha = sha(vf / "valid_logits.npy")
        require(entry["validation_sha256"] == val_sha and val["run"] == run.name and val["seed"] == seed
                and val["epoch"] == raw["epoch"] and val["count"] == len(valid)
                and val["files"] == graph[key]["files"]
                and val["validation_ids_sha256"] == parts["valid"]["ids_sha256"] and val["weights"] == GRID
                and val["prior_sha256"] == prior_sha and val["prior_metadata_sha256"] == prior_meta_sha
                and val["feature_metadata_sha256"] == inputs["feature_metadata_sha256"]
                and val["model_settings"] == {k: v for k, v in raw["config"].items() if k != "seed"}
                and val["valid_logits_sha256"] == entry["valid_logits_sha256"] == valid_logits_sha,
                f"Validation grid artifacts differ for {run}")
        hits, empty = calibration_hits(array(vf / "valid_logits.npy"), prior, valid, targets["valid"],
                                       array(run / "valid_predictions.npy"))
        require(hits == val["hits"] == entry["hits"] and entry["count"] == len(valid)
                and entry["epoch"] == raw["epoch"] and entry["feature_metadata_sha256"] == val["feature_metadata_sha256"]
                and entry["prior_sha256"] == prior_sha and hits[0] == raw["validation_hits"] and empty == val["no_prior_rows"],
                "Independent validation grid disagrees with the validation record")
        out, report = calibrated[seed]
        test_logit_sha, prediction_sha = sha(out / "test_logits.npy"), sha(out / "test_predictions.npy")
        require(report["lock_sha256"] == lock_sha and report["epoch"] == raw["epoch"]
                and report["run"] == run.name and report["generation"] == entry["generation"]
                and report["checkpoint_sha256"] == key and report["prior_sha256"] == prior_sha
                and report["root_seeds"] == roots and report["winner_weight"] == deployed_weight
                and report["validation_sha256"] == val_sha and report["predictions_sha256"] == prediction_sha
                and report["test_logits_sha256"] == test_logit_sha, "Invalid calibrated test identity")
        deployed = array(out / "test_predictions.npy")
        missing = replay_test(array(out / "test_logits.npy"), prior, test_ids, array(run / "test_predictions.npy"),
                              deployed, deployed_weight)
        hit = deployed == targets["test"]
        score(report, int(hit.sum()), len(hit), out / "test.json")
        vh = hits[GRID.index(deployed_weight)]
        replay = report.get("validation_replay")
        if replay is not None:
            require(replay["hits"] == vh and replay["count"] == len(valid), "Invalid calibrated validation replay")
        if "no_prior_rows" in report:
            require(report["no_prior_rows"] == missing, "Wrong number of missing-prior test rows")
        rows.append(dict(run=run.name, seed=seed, epoch=raw["epoch"], generation=graph[key]["generation"],
                         root_seeds=roots, lineage=graph, checkpoint_sha256=key, raw_lock_sha256=raw["lock_sha256"],
                         validation_count=len(valid), raw_validation_hits=hits[0], validation_grid_hits=hits,
                         fused_validation_hits=vh, validation_sha256=val_sha, valid_logits_sha256=valid_logits_sha,
                         test_count=len(hit), raw_test_hits=raw["test_hits"], raw_test_accuracy=raw["test_accuracy"],
                         fused_test_hits=int(hit.sum()), fused_test_accuracy=float(hit.mean()),
                         raw_only_correct=int(np.count_nonzero(raw_correct & ~hit)),
                         fused_only_correct=int(np.count_nonzero(hit & ~raw_correct)),
                         test_logits_sha256=test_logit_sha, raw_predictions_sha256=raw["test_predictions_sha256"],
                         fused_predictions_sha256=prediction_sha))
    require(all(p == lock["protocol"] for p in plans) and all(i == identities[0] for i in identities),
            "Model settings, features, ordered teacher architecture or ancestor sharing pattern differ across seeds")
    totals = np.sum([r["validation_grid_hits"] for r in rows], axis=0).tolist()
    best = GRID[int(np.argmax(totals))]
    require(totals == lock["total_hits"] and lock["total_count"] == len(runs) * len(valid)
            and lock["pooled_best_weight"] == best, "Incorrect pooled validation winner")
    source_lock = lock.get("source_weight_lock_sha256")
    if source_lock:
        require(args.weight_lock is not None, "Supply the preselected validation lock with --weight-lock")
        path = stage / args.weight_lock
        source = read(path)
        require(sha(path) == source_lock and source["winner_weight"] == deployed_weight
                and source["weights"] == GRID and source["checkpoints"] and len(source["total_hits"]) == len(GRID)
                and GRID[int(np.argmax(source["total_hits"]))] == deployed_weight, "Incorrect preselected weight")
    else:
        require(deployed_weight == best, "Deployed weight differs from independently recomputed pooled winner")
    summary = {}
    for arm in ("raw", "fused"):
        for split in ("validation", "test"):
            values = [r[arm + "_" + split + "_hits"] / r[split + "_count"] for r in rows]
            summary[arm + "_" + split] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values))
    return dict(official=official, runs=sorted(rows, key=lambda r: r["seed"]), aggregate_accuracy=summary,
                weights=GRID, pooled_validation_hits=totals, pooled_best_weight=best,
                winner_weight=deployed_weight, source_weight_lock_sha256=source_lock, lock_sha256=lock_sha,
                prior_sha256=prior_sha, prior_metadata_sha256=prior_meta_sha,
                all_supervised_root_seeds=sorted(used_roots), distinct_trained_checkpoints=len(used_nodes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."))
    for key in ("cache", "zip", "lock", "prior", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("runs", "calibrations"):
        p.add_argument("--" + key, type=Path, nargs="+", required=True)
    p.add_argument("--raw-lock", type=Path, help="Standard train.py lock for the three base test replays")
    p.add_argument("--weight-lock", type=Path, help="Previously frozen validation-only weight lock, if used")
    args = p.parse_args()
    result = verify(args)
    out = args.stage / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mag-family-audit-", dir=out.parent) as work:
        tmp = Path(work) / "audit.json"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out)
    print(json.dumps(result["aggregate_accuracy"]), flush=True)


if __name__ == "__main__":
    main()
