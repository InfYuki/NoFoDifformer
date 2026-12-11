"""Continue MAG distillation from two independently seeded, provenance-matched distilled teachers."""

import argparse
import hashlib
import math
from pathlib import Path
import re

import numpy as np
import torch

from large_graph_opt.mag_opt import selftrain as kd
from large_graph_opt.mag_opt import train as base


def raw_ids_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int64)).hexdigest()


def protocol(config):
    """Ignore seed and artifact/lock identity; retain all hyperparameters and ordered parent fingerprints."""
    settings = {k: v for k, v in config.items() if k != "seed"}
    if "distillation" in settings:
        settings["distillation"] = {k: v for k, v in settings["distillation"].items()
                                    if k not in ("audit_sha256", "teacher_lock_sha256")}
    return settings


def check_pair(a, b):
    if (a["seed"] == b["seed"] or a["files"]["best.pt"] == b["files"]["best.pt"]
            or a["generation"] != b["generation"] or a["inputs"] != b["inputs"]
            or protocol(a["config"]) != protocol(b["config"])):
        raise ValueError("Teachers must have different seeds and identical settings, sources and ordered parents")


def find_parent(root, sibling, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid run name {name!r}")
    if (sibling / name / "config.json").is_file():
        return (sibling / name).resolve()
    matches = [p.resolve() for p in root.rglob(name) if (p / "config.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one ancestor named {name} under {root}, found {len(matches)}")
    return matches[0]


def audit_check(audit, dist, result, ids, graph):
    n = ids[0]
    accepted = audit["accepted"]
    counts = audit["confidence_histogram_counts"]
    if (audit["true_label_source"] != "y_train.npy"
            or audit["selection_label_source"] != "y_valid.npy; model selection only"
            or (audit["candidates"], audit["training_ids_sha256"], audit["candidate_ids_sha256"]) != ids
            or not 0 < accepted <= n or accepted != result["pseudo_count"]
            or not math.isclose(audit["coverage"], accepted / n) or result["pseudo_coverage"] != audit["coverage"]
            or (audit["confidence_threshold"], audit["temperature"], audit["kd_weight"]) !=
               (dist["confidence"], dist["temperature"], dist["weight"])
            or len(counts) != 10 or min(counts) < 0 or sum(counts) != n
            or not all(re.fullmatch("[0-9a-f]{64}", audit[k]) for k in ("accepted_ids_sha256", "target_fp32_sha256"))):
        raise ValueError("Inconsistent pseudo-label provenance, training coverage or hyperparameters")
    if dist.get("generation", 1) >= 2 and audit.get("teacher_lineage") != graph:
        raise ValueError("An ancestor in the stored lineage differs from its source artifacts")


def verify_lineage(args, feat, train, data):
    mask = np.ones(data["num_nodes_by_type"]["paper"], dtype=bool)
    mask[train] = False
    others = np.flatnonzero(mask)
    ids = (len(others), raw_ids_sha(train), raw_ids_sha(others))
    root = (args.lineage_root or args.teachers[0].parent).resolve(strict=True)
    sources = {"selftrain": base.digest(Path(kd.__file__)), "refine": base.digest(Path(__file__))}
    cache = {}
    visiting = set()

    def verify(path):
        path = path.resolve(strict=True)
        if path in visiting:
            raise ValueError(f"Cycle in recorded teacher lineage at {path}")
        if path in cache:
            return cache[path]
        visiting.add(path)
        files = base.fingerprints(path)
        cfg = base.read_json(path / "config.json")
        inputs = base.read_json(path / "inputs.json")
        result = base.read_json(path / "result.json")
        if (cfg["spectrum"] != "learned" or inputs != kd.current_identity(args, feat, cfg)
                or result["seed"] != cfg["seed"] or result["train_count"] != len(train)
                or result["validation_count"] != data["splits"]["valid"]["count"]):
            raise ValueError(f"Source, split coverage or model identity mismatch at {path}")
        # Inspect every ancestor's actual checkpoint, including supervised roots.
        ckpt = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if (ckpt["config"] != cfg or ckpt["epoch"] != result["epoch_best"]
                or ckpt["valid"]["hits"] != result["validation_hits"]):
            raise ValueError(f"Checkpoint disagrees with its training run at {path}")
        del ckpt
        graph = {}
        parents = []
        dist = cfg.get("distillation")
        generation = 0
        if dist is not None:
            for ref in dist["teacher_fingerprints"]:
                parent, ancestors = verify(find_parent(root, path.parent, ref["run"]))
                if ref["files"] != parent["files"] or ref["seed"] != parent["seed"]:
                    raise ValueError(f"Ancestor of {path.name} differs from its recorded weights or artifacts")
                parents.append(parent)
                graph.update(ancestors)
            if len(parents) != 2:
                raise ValueError("Each distilled model requires two parents")
            check_pair(*parents)
            if parents[0]["inputs"] != inputs:
                raise ValueError("Graph or supervised feature identities changed across generations")
            generation = parents[0]["generation"] + 1
            code = sources["selftrain" if generation == 1 else "refine"]
            if (dist["script_sha256"] != code or dist.get("generation", 1) != generation
                    or (generation > 1 and dist.get("selftrain_sha256") != sources["selftrain"])
                    or dist["audit_sha256"] != base.digest(path / "pseudo_audit.json")):
                raise ValueError(f"Invalid generation, distillation source or pseudo-label audit at {path}")
            audit = base.read_json(path / "pseudo_audit.json")
            audit_check(audit, dist, result, ids, graph)
            if generation > 1 and (audit["generation"], audit["refine_sha256"], audit["selftrain_sha256"],
                                   audit["train_labels_sha256"]) != (generation, code, sources["selftrain"],
                                                                    data["splits"]["train"]["labels_sha256"]):
                raise ValueError("Recorded refinement sources or supervised labels disagree with the official input")
        rec = dict(run=path.name, config=cfg, files=files, inputs=inputs, generation=generation,
                   best_epoch=result["epoch_best"], seed=cfg["seed"])
        graph[files["best.pt"]] = dict(run=path.name, seed=cfg["seed"], generation=generation, files=files,
                                       parents=[r["files"]["best.pt"] for r in parents],
                                       pseudo_audit_sha256=dist["audit_sha256"] if dist else None,
                                       script_sha256=dist["script_sha256"] if dist else inputs["trainer_sha256"])
        visiting.remove(path)
        cache[path] = rec, graph
        return rec, graph

    pair = [verify(p) for p in args.teachers]
    records = [rec for rec, _ in pair]
    check_pair(*records)
    if records[0]["generation"] == 0:
        raise ValueError("Use selftrain.py for the first distillation generation")
    if args.teacher_lock:
        lock = base.read_json(args.teacher_lock)["checkpoints"]
        if any(sum(e["files"] == rec["files"] and e["epoch"] == rec["best_epoch"]
                   for e in lock) != 1 for rec in records):
            raise ValueError("Teachers differ from the supplied selection lock")
    return records, {**pair[0][1], **pair[1][1]}, sources


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if (not 0 <= args.confidence <= 1 or not 0 < args.weight < math.inf or not 0 < args.temperature < math.inf
            or not 0 <= args.seed < 2**32 or min(args.epochs, args.patience) < 1 or not 0 < args.lr < math.inf
            or (args.batch_size is not None and args.batch_size < 1)):
        raise ValueError("Invalid optimization or distillation settings")
    data, feat = base.read_metadata(args)
    device = base.device_setup(args.device, args.seed)
    training = base.load_split(args, "train", data, device)
    records, lineage, sources = verify_lineage(args, feat, training[0].cpu().numpy(), data)
    cfg = {**records[0]["config"], "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
           "lr": args.lr, "warmup_epochs": 0}
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    generation = records[0]["generation"] + 1
    cfg["distillation"] = dict(generation=generation, script_sha256=sources["refine"],
                               selftrain_sha256=sources["selftrain"], init=args.init, confidence=args.confidence,
                               temperature=args.temperature, weight=args.weight,
                               teacher_fingerprints=[{k: r[k] for k in ("run", "seed", "files")} for r in records],
                               teacher_lock_sha256=base.digest(args.teacher_lock) if args.teacher_lock else None)
    tables = base.load_tables(args, cfg, data, feat, device)
    teachers = kd.teacher_models(args, records, data, feat, device)
    rows, probs, audit = kd.pseudo_labels(args, teachers, tables, training[0], cfg)
    audit.update(generation=generation, teacher_lineage=lineage, selftrain_sha256=sources["selftrain"],
                 refine_sha256=sources["refine"], train_labels_sha256=data["splits"]["train"]["labels_sha256"])
    base.device_setup(args.device, cfg["seed"])
    student = base.build(cfg, data, feat, device)
    if args.init != "fresh":
        student.load_state_dict(teachers[0 if args.init == "teacher-a" else 1].state_dict())
    del teachers
    validation = base.load_split(args, "valid", data, device)
    kd.fit(args, cfg, student, tables, training, validation, (rows, probs), audit, records[0]["inputs"], device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--teachers", nargs=2, type=Path, required=True)
    p.add_argument("--teacher-lock", type=Path)
    p.add_argument("--lineage-root", type=Path, help="Ancestor run directory (default: first teacher's parent)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--confidence", type=float, default=.6)
    p.add_argument("--weight", type=float, default=.3)
    p.add_argument("--temperature", type=float, default=2.)
    p.add_argument("--init", choices=("teacher-a", "teacher-b", "fresh"), default="teacher-a")
    run(p.parse_args())


if __name__ == "__main__":
    main()
