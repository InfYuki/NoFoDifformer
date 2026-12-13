"""Audit the separately locked XXL learning-rate experiment on ogbn-papers100M."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from extreme_results import CACHES, COMMON, SIZES, paired_comparison
from verify_scaled_runs import TEST, VALID, metric, read_run


BASE_LR, LOW_LR = COMMON["lr"], 0.00005
DEV_SEEDS = (41, 43)
FORMAL_SEEDS = (0, 1, 2)
XXL = dict(width=4096, depth=16, heads=64, parameters=SIZES[(4096, 16)], world_size=32,
           batch_size=128, min_global_batch=4064, max_global_batch=4096,
           bench_steps=0, count_only=False, shard_optimizer=True, optimizer="ZeroRedundancyOptimizer")


def contains_test_metric(record):
    if isinstance(record, dict):
        return any("test" in key.lower() or contains_test_metric(value) for key, value in record.items())
    if isinstance(record, list):
        return any(contains_test_metric(value) for value in record)
    return False


def audit_run(folder, held_out):
    row, recipe = read_run(folder, held_out=held_out)
    config = json.loads((folder / "config.json").read_text())
    records = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    result = records[-1]
    epochs = records[:-1]
    lr = config["lr"]
    if lr not in (BASE_LR, LOW_LR):
        raise ValueError(f"Unexpected learning rate in {folder}")
    expected = {**COMMON, **XXL, "lr": lr, "skip_test": not held_out}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"XXL configuration differs from the locked protocol in {folder}")
    if any(recipe[key] != value for key, value in CACHES.items()):
        raise ValueError(f"Unexpected data source in {folder}")
    if result["event"] != "result" or any(event["event"] != "epoch" for event in epochs):
        raise ValueError(f"Unexpected event sequence in {folder}")
    if not held_out and (contains_test_metric(records) or "restored_valid" in result):
        raise ValueError(f"Validation-only evidence contains held-out evaluation in {folder}")
    best_hits, best_epoch = -1, 0
    for event in epochs:
        epoch = event["epoch"]
        if event["valid"]["hits"] > best_hits:
            best_hits, best_epoch = event["valid"]["hits"], epoch
        stop = epoch == config["epochs"] or epoch - best_epoch >= config["patience"]
        warmup = config["warmup_epochs"]
        if epoch <= warmup:
            factor = epoch / warmup
        else:
            phase = (epoch - warmup - 1) / (config["epochs"] - warmup - 1)
            factor = .05 + .95 * (1 + math.cos(math.pi * phase)) / 2
        if (event["best_epoch"] != best_epoch or stop != (epoch == len(epochs))
                or event["optimizer_steps"] != 295 or not math.isclose(event["lr"], lr * factor, rel_tol=1e-12)):
            raise ValueError(f"Invalid checkpoint, stop rule, update count or learning rate at {folder} epoch {epoch}")
    if held_out:
        metric(result["restored_valid"], VALID)
        if result["restored_valid"]["hits"] != best_hits:
            raise ValueError(f"Restored validation disagrees with selected checkpoint in {folder}")
    # Compare the complete normalized configuration for every arm except the learning rate.
    recipe.pop("lr")
    return lr, row, recipe


def collect(folders, held_out, expected, shared_recipe):
    runs = {}
    for folder in folders:
        lr, row, recipe = audit_run(folder, held_out)
        key = (lr, row["seed"])
        if key not in expected or key in runs:
            raise ValueError(f"Duplicate or unexpected learning rate and seed {key} in {folder}")
        if shared_recipe is None:
            shared_recipe = recipe
        elif recipe != shared_recipe:
            differences = sorted(k for k in recipe.keys() | shared_recipe.keys()
                                 if k not in recipe or k not in shared_recipe or recipe[k] != shared_recipe[k])
            raise ValueError(f"Unmatched configuration in {folder}: {differences}")
        runs[key] = row
    if expected != runs.keys():
        raise ValueError(f"Missing learning rates and seeds: {sorted(expected - runs.keys())}")
    return runs, shared_recipe


def formal_summary(runs, lr):
    rows = [runs[lr, seed] for seed in FORMAL_SEEDS]
    summary = {"runs": rows}
    for split, key in (("valid", "validation_percent"), ("test", "test_percent")):
        values = [row[key] for row in rows]
        summary[split] = dict(mean=mean(values), sample_std=stdev(values))
    paired_rows = [dict(seed=row["seed"], valid=row["validation_percent"], test=row["test_percent"]) for row in rows]
    summary["paired_deltas_pp"] = {name: paired_comparison(paired_rows, name) for name in ("feature", "label")}
    return summary


def summarize(dev, original=(), low=(), decision_only=False):
    if decision_only and (original or low):
        raise ValueError("Decision-only mode accepts only development runs")
    expected = {(lr, seed) for lr in (BASE_LR, LOW_LR) for seed in DEV_SEEDS}
    development, recipe = collect(dev, False, expected, None)
    pairs = []
    for seed in DEV_SEEDS:
        base = development[BASE_LR, seed]
        candidate = development[LOW_LR, seed]
        delta = candidate["validation_hits"] - base["validation_hits"]
        pairs.append(dict(seed=seed, base=base, low=candidate, delta_hits=delta, delta_pp=100 * delta / VALID))
    summed_hits = sum(pair["delta_hits"] for pair in pairs)
    # 0.10 percentage points = 1/1,000 of the official validation split.
    promote = all(pair["delta_hits"] > 0 for pair in pairs) and 1000 * summed_hits >= len(pairs) * VALID
    output = dict(promote=promote, development=pairs, mean_delta_pp=100 * summed_hits / (len(pairs) * VALID))
    if decision_only:
        return output
    baseline, _ = collect(original, True, {(BASE_LR, seed) for seed in FORMAL_SEEDS}, recipe)
    output["original_xxl"] = formal_summary(baseline, BASE_LR)
    if promote:
        confirmed, _ = collect(low, True, {(LOW_LR, seed) for seed in FORMAL_SEEDS}, recipe)
        selected = formal_summary(confirmed, LOW_LR)
        comparison = {}
        for split, key, count in (("valid", "validation_hits", VALID), ("test", "test_hits", TEST)):
            deltas = [100 * (confirmed[LOW_LR, seed][key] - baseline[BASE_LR, seed][key]) / count
                      for seed in FORMAL_SEEDS]
            comparison[split] = dict(by_seed=deltas, mean=mean(deltas), sample_std=stdev(deltas))
        selected["paired_deltas_pp"]["original_xxl"] = comparison
        output["low_lr_xxl"] = selected
    elif low:
        raise ValueError("Low-LR formal runs supplied after a negative development decision")
    output["selected_lr"] = LOW_LR if promote else BASE_LR
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", nargs=4, type=Path, required=True, help="Four validation-only runs, any order")
    parser.add_argument("--original", nargs=3, type=Path, default=(), help="Original XXL formal seeds 0, 1, 2")
    parser.add_argument("--low", nargs=3, type=Path, default=(), help="Promoted low-LR formal seeds 0, 1, 2")
    parser.add_argument("--decision-only", action="store_true", help="Evaluate only the development trigger")
    args = parser.parse_args()
    print(json.dumps(summarize(args.dev, args.original, args.low, args.decision_only), indent=2, allow_nan=False))
