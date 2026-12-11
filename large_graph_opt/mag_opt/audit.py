"""Audit frozen MAG predictions against the official ZIP and compare paired paper outcomes."""

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from large_graph_opt.mag.audit import official_partitions, read, require, sha


def score(record, hits, count, context):
    require((record["hits"], record["count"]) == (hits, count) and
            math.isclose(record["accuracy"], hits / count, rel_tol=0, abs_tol=1e-12),
            f"Incorrect score in {context}")


def predictions(path, labels):
    pred = np.load(path, allow_pickle=False)
    require(pred.shape == labels.shape and pred.dtype.kind in "iu" and pred.min() >= 0
            and pred.max() < 349, f"Invalid predictions in {path}")
    return pred == labels


def best_validation(folder, result, count):
    with (folder / "epochs.csv").open(newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    require(epochs, f"Missing training curve in {folder}")
    for epoch, row in enumerate(epochs, 1):
        hits = int(row["valid_hits"])
        require(int(row["epoch"]) == epoch and int(row["valid_count"]) == count
                and 0 <= hits <= count and math.isclose(float(row["valid_accuracy"]), hits / count,
                rel_tol=0, abs_tol=1e-12), f"Invalid validation curve entry in {folder}, epoch {epoch}")
    win = max(epochs, key=lambda row: int(row["valid_hits"]))
    epoch, hits = int(win["epoch"]), int(win["valid_hits"])
    require(result["epoch_best"] == epoch and result["validation_hits"] == hits
            and result["validation_count"] == count and math.isclose(result["validation"],
            hits / count, rel_tol=0, abs_tol=1e-12), f"Incorrect frozen validation result in {folder}")
    return epoch, hits


def external_lock(folder, expected, supplied):
    if supplied:
        candidates = supplied
    else:
        candidates = (p for parent in (folder, folder.parent, folder.parent.parent)
                      for p in sorted(parent.glob("*.json")))
    for path in candidates:
        if sha(path) == expected:
            return path
    raise ValueError(f"Cannot locate selection lock {expected} for {folder}. Pass its path with --locks.")


def run_record(folder, targets, partitions, metadata_sha, locks):
    cfg, fit, test, inputs = (read(folder / name) for name in
                              ("config.json", "result.json", "test.json", "inputs.json"))
    y, v = targets["test"], targets["valid"]
    epoch, valid_hits = best_validation(folder, fit, len(v))
    score(test["validation_replay"], valid_hits, len(v), folder / "test.json")
    require(test["epoch"] == epoch, f"Wrong test epoch in {folder}")
    correct = predictions(folder / "test_predictions.npy", y)
    hits = int(correct.sum())
    score(test, hits, len(y), folder / "test.json")
    checkpoint = sha(folder / "best.pt")
    test_hash = sha(folder / "test_predictions.npy")
    require(checkpoint == test["checkpoint_sha256"] and test_hash == test["predictions_sha256"],
            f"Checkpoint or test prediction hash mismatch in {folder}")
    valid_sha = None
    if "lock_sha256" in test:
        lock_path = external_lock(folder, test["lock_sha256"], locks)
        expected = {name: sha(folder / name) for name in
                    ("config.json", "inputs.json", "result.json", "valid_predictions.npy")}
        expected["best.pt"] = checkpoint
        entries = [entry for entry in read(lock_path)["checkpoints"] if entry["files"] == expected]
        require(len(entries) == 1, f"Run files differ from selection lock for {folder}")
        entry = entries[0]
        require(entry["epoch"] == epoch and entry["validation_hits"] == valid_hits
                and entry["seed"] == cfg["seed"] == fit["seed"] == test["seed"],
                f"Run results differ from selection lock for {folder}")
        require(inputs["cache_metadata_sha256"] == metadata_sha, f"Source cache mismatch for {folder}")
        require(predictions(folder / "valid_predictions.npy", v).sum() == valid_hits,
                f"Official validation predictions disagree with training lock in {folder}")
        valid_sha = expected["valid_predictions.npy"]
    else:
        lock_path = folder / "lock.json"
        entry = read(lock_path)
        require(entry["checkpoint_sha256"] == checkpoint and entry["inputs_sha256"] == sha(folder / "inputs.json")
                and (entry["epoch"], entry["validation_hits"], entry["validation_count"]) ==
                (epoch, valid_hits, len(v)), f"Legacy validation lock differs for {folder}")
        require(test["split"] == "test" and test["test_inputs"] == partitions["test"]
                and inputs["split"] == "time" and inputs["train_count"] == partitions["train"]["count"]
                and inputs["valid_count"] == len(v), f"Legacy official split mismatch for {folder}")
    row = dict(name=folder.name, path=str(folder), config=cfg, seed=cfg["seed"], epoch=epoch,
               validation_hits=valid_hits, validation_count=len(v), validation_accuracy=valid_hits / len(v),
               valid_predictions_sha256=valid_sha, validation_evidence=("official ZIP labels and frozen predictions"
               if valid_sha else "legacy curve, checkpoint lock and validation replay"),
               test_hits=hits, test_count=len(y), test_accuracy=hits / len(y),
               test_predictions_sha256=test_hash, checkpoint_sha256=checkpoint,
               lock_path=str(lock_path), lock_sha256=sha(lock_path), training=fit)
    return row, correct, inputs


GRID = [0., .05, .10, .20, .35, .50]


def calibration_hits(logits, prior, valid_ids, labels, raw):
    require(logits.shape == (len(labels), 349) and logits.dtype == np.float32, "Invalid frozen logits")
    hits = np.zeros(len(GRID), np.int64)
    empty_count = 0
    for start in range(0, len(labels), 2048):
        sl = slice(start, start + 2048)
        x = logits[sl]
        p = prior[valid_ids[sl]].astype(np.float32)
        require(np.isfinite(x).all() and np.isfinite(p).all() and (p >= 0).all(), "Invalid logits or prior")
        # Float32 arithmetic matches the deployed inference rule, including its tie behavior.
        psum = p.sum(axis=1, keepdims=True)
        empty = psum[:, 0] == 0
        empty_count += int(empty.sum())
        p /= np.where(empty[:, None], 1., psum)
        prob = np.exp(x - np.max(x, axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        plain = x.argmax(axis=1)
        require(np.array_equal(plain, raw[sl]), "Raw validation predictions differ from calibration logits")
        for j, weight in enumerate(GRID):
            if weight == 0:
                pred = plain
            else:
                pred = ((1 - weight) * prob + weight * p).argmax(axis=1)
                pred[empty] = plain[empty]
            hits[j] += np.count_nonzero(pred == labels[sl])
    return hits.tolist(), empty_count


def calibration_records(folders, bases, locks, prior_path, cache, official, targets, metadata_sha):
    require(prior_path is not None, "Supply --prior LABEL_BANK/prior.npy for calibration runs")
    partitions = official["partitions"]
    prior_meta = read(prior_path.parent / "metadata.json")
    prior_sha, prior_meta_sha = sha(prior_path), sha(prior_path.parent / "metadata.json")
    source = prior_meta["input_sha256"]
    require(prior_meta["sha256"][prior_path.name] == prior_sha and source["metadata.json"] == metadata_sha
            and prior_meta["label_files_opened"] == ["y_train.npy"]
            and source["train.npy"] == partitions["train"]["ids_sha256"]
            and source["y_train.npy"] == partitions["train"]["labels_sha256"]
            and prior_meta["archive_sha256"] == official["source_sha256"], "Incorrect calibration prior provenance")
    require({str(r["fold"]) for r in prior_meta["folds"]} == {"0", "1", "2", "3", "4", "nontrain"}
            and all(r["source_target_intersection"] == 0 for r in prior_meta["folds"]), "Invalid prior folds")
    prior = np.load(prior_path, mmap_mode="r", allow_pickle=False)
    require(prior.shape == (sum(p["count"] for p in partitions.values()), 349), "Unexpected prior shape")
    valid_ids = np.load(cache / "valid.npy", allow_pickle=False)
    base_by_hash = {sha(p / "best.pt"): p for p in bases}
    available = set(folders)
    for p in folders:
        available.update(path.parent for path in p.parent.glob("*/validation.json"))
    by_hash = {sha(p / "validation.json"): p for p in available}
    verified = {}
    for lock_path in {external_lock(f, read(f / "test.json")["lock_sha256"], locks) for f in folders}:
        lock = read(lock_path)
        records = []
        for entry in lock["checkpoints"]:
            f = by_hash.get(entry["validation_sha256"])
            require(f is not None, "Missing validation directory for a seed in the calibration lock")
            val = read(f / "validation.json")
            base = base_by_hash.get(entry["checkpoint_sha256"])
            require(base is not None, f"Supply the base training directory for {f} with --base-runs")
            files = {name: sha(base / name) for name in
                     ("inputs.json", "config.json", "best.pt", "result.json", "valid_predictions.npy")}
            cfg, fit, inputs = (read(base / key) for key in ("config.json", "result.json", "inputs.json"))
            v = targets["valid"]
            epoch, raw_hits = best_validation(base, fit, len(v))
            require(val["files"] == files and entry["run"] == val["run"] and
                    entry["seed"] == val["seed"] == cfg["seed"] and val["epoch"] == epoch
                    and val["model_settings"] == {k: v for k, v in cfg.items() if k != "seed"}
                    and val["prior_sha256"] == prior_sha and val["prior_metadata_sha256"] == prior_meta_sha
                    and val["feature_metadata_sha256"] == inputs["feature_metadata_sha256"]
                    and inputs["cache_metadata_sha256"] == metadata_sha and val["weights"] == GRID
                    and val["validation_ids_sha256"] == partitions["valid"]["ids_sha256"]
                    and val["count"] == len(v)
                    and val["valid_logits_sha256"] == sha(f / "valid_logits.npy"), f"Invalid calibration inputs in {f}")
            logits = np.load(f / "valid_logits.npy", mmap_mode="r", allow_pickle=False)
            raw = np.load(base / "valid_predictions.npy", allow_pickle=False)
            hits, empty = calibration_hits(logits, prior, valid_ids, v, raw)
            require(hits == val["hits"] and raw_hits == hits[0] and empty == val["no_prior_rows"],
                    f"Validation grid differs from official labels in {f}")
            records.append((f, val, base, cfg, fit, inputs))
        seeds = [r[1]["seed"] for r in records]
        require(seeds and len(set(seeds)) == len(seeds) and seeds == lock["seeds"], "Invalid pooled seed list")
        totals = np.sum([r[1]["hits"] for r in records], axis=0).tolist()
        j = int(np.argmax(totals))
        require(lock["weights"] == GRID and totals == lock["total_hits"]
                and lock["winner_weight"] == GRID[j] and lock["total_count"] == len(v) * len(records)
                and all(r[1][k] == records[0][1][k] for r in records for k in
                    ("feature_metadata_sha256", "calibration_sha256", "model_settings")), "Invalid pooled selection")
        for f, val, base, cfg, fit, inputs in records:
            if f not in folders:
                continue
            test = read(f / "test.json")
            y = targets["test"]
            correct = predictions(f / "test_predictions.npy", y)
            hits = int(correct.sum())
            score(test, hits, len(y), f / "test.json")
            vhit = val["hits"][j]
            require(test["lock_sha256"] == sha(lock_path) and test["epoch"] == val["epoch"]
                    and test["seed"] == val["seed"] and test["prior_sha256"] == prior_sha
                    and test["checkpoint_sha256"] == val["files"]["best.pt"] and test["winner_weight"] == GRID[j]
                    and test["validation_replay"]["hits"] == vhit and test["validation_replay"]["count"] == len(v)
                    and test["predictions_sha256"] == sha(f / "test_predictions.npy"), f"Invalid calibrated test in {f}")
            row = dict(name=f.name, path=str(f), base_run=str(base), config=dict(cfg, prior_weight=GRID[j]),
                       seed=cfg["seed"], epoch=val["epoch"], validation_hits=vhit, validation_count=len(v),
                       validation_accuracy=vhit / len(v), validation_grid_hits=val["hits"], prior_grid=GRID,
                       validation_evidence="official ZIP labels, frozen logits and train-label prior",
                       valid_logits_sha256=val["valid_logits_sha256"], test_hits=hits, test_count=len(y),
                       test_accuracy=hits / len(y), test_predictions_sha256=test["predictions_sha256"],
                       checkpoint_sha256=test["checkpoint_sha256"], prior_sha256=prior_sha, lock_path=str(lock_path),
                       lock_sha256=test["lock_sha256"], training=fit)
            verified[f] = row, correct, dict(inputs, prior_sha256=prior_sha)
    return verified


def paired(rows, masks):
    comparison = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = masks[i], masks[j]
        both = int(np.sum(a & b))
        left = rows[i]["test_hits"] - both
        right = rows[j]["test_hits"] - both
        delta = right - left
        comparison.append(dict(left=rows[i]["path"], right=rows[j]["path"], count=len(a),
                               both_correct=both, both_wrong=len(a) - left - right - both,
                               left_only_correct=left, right_only_correct=right,
                               right_minus_left_hits=delta, right_minus_left_pp=100 * delta / len(a)))
    return comparison


def seed_groups(rows, identities):
    groups = {}
    for row, identity in zip(rows, identities):
        config = dict(row["config"])
        del config["seed"]
        key = json.dumps([config, identity], sort_keys=True)
        groups.setdefault(key, []).append(row)
    result = []
    for members in groups.values():
        seeds = [r["seed"] for r in members]
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            continue
        scores = [r["test_accuracy"] for r in members]
        result.append(dict(runs=[r["path"] for r in members], seeds=seeds,
                           test_accuracy_mean=statistics.mean(scores),
                           test_accuracy_sample_std=statistics.stdev(scores)))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--zip", type=Path, required=True)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--locks", type=Path, nargs="+")
    cli.add_argument("--base-runs", type=Path, nargs="+", default=[], help="Training directories for calibrated runs")
    cli.add_argument("--prior", type=Path, help="Training-label prior matrix for calibrated runs")
    cli.add_argument("--out", type=Path, required=True, help="A .json file or a directory for comparison.json")
    args = cli.parse_args()
    cache = args.cache.resolve(strict=True)
    folders = [p.resolve(strict=True) for p in args.runs]
    require(len(set(folders)) == len(folders), "The same run directory was supplied twice")
    official, targets = official_partitions(args.zip, cache, read(cache / "metadata.json"))
    metadata_sha = sha(cache / "metadata.json")
    cal = [p for p in folders if "winner_weight" in read(p / "test.json")]
    base = [p for p in folders if p not in cal]
    records = {p: run_record(p, targets, official["partitions"], metadata_sha, args.locks) for p in base}
    if cal:
        records.update(calibration_records(cal, set(base + args.base_runs), args.locks, args.prior,
                                           cache, official, targets, metadata_sha))
    rows, masks, inputs = zip(*(records[p] for p in folders))
    result = dict(official=official, runs=rows, paired=paired(rows, masks), seed_groups=seed_groups(rows, inputs))
    out = args.out if args.out.suffix.lower() == ".json" else args.out / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix="mag-paired-") as temp:
        new = Path(temp) / "comparison.json"
        new.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        new.replace(out)
    print(f"Verified {len(rows)} runs on {len(targets['test'])} official test papers; saved {out}")


if __name__ == "__main__":
    main()
