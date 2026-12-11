"""Verify validation selection and fixed-seed test summaries from scaled_train logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


TRAIN, VALID, TEST = 1_207_179, 125_265, 214_338
DEFAULTS = dict(graph_roles=1, bank_init="random", view_norm=False, label_smoothing=0.,
                warmup_epochs=0, lr_schedule="constant", recent_half_life=0.,
                group_encoders=False, pool_views=False, label_input=False, temporal_prior=False, prior_strength=0.,
                recent_floor=0.5)


def metric(summary, total):
    if (summary["count"] != total or not isinstance(summary["hits"], int)
            or not 0 <= summary["hits"] <= total or not math.isfinite(summary["loss"])
            or not math.isclose(summary["accuracy"], summary["hits"] / total, abs_tol=1e-12)):
        raise ValueError(f"Invalid metric for {total} official examples")
    return 100. * summary["hits"] / total


def read_run(folder, held_out):
    cfg = json.loads((folder / "config.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    log = (folder / "events.jsonl").read_bytes()
    records = [json.loads(line) for line in log.splitlines()]
    epochs = [e for e in records if e["event"] == "epoch"]
    if (cfg["train_nodes"] != TRAIN or cfg["bench_steps"] or cfg["skip_test"] == held_out
            or ("test" in result) != held_out or not epochs or records[-1] != result):
        raise ValueError(f"Unexpected run type or incomplete records in {folder}")
    for i, e in enumerate(epochs, 1):
        if (e["epoch"] != i or e["train_items"] != TRAIN or e["optimizer_steps"] < 1
                or e["train_seconds"] <= 0 or not math.isfinite(e["train_loss"])):
            raise ValueError(f"Invalid training epoch in {folder}")
        metric(e["valid"], VALID)
    best = max(epochs, key=lambda e: e["valid"]["hits"])
    if (best["epoch"] != result["best_epoch"] or best["valid"] != result["valid"]
            or len(epochs) != result["stop_epoch"]):
        raise ValueError(f"Checkpoint does not match validation rule in {folder}")
    effective = {**DEFAULTS, **cfg}
    # Local paths and data partitioning seeds vary between runs. Preserve every
    # optimization, architecture and data-source choice when comparing recipes.
    paths = ("data", "terms_cache", "year_cache", "label_cache", "symmetric_companion")
    recipe = {k: v for k, v in effective.items() if k not in {"out", "seed", "skip_test", *paths}}
    for k in paths:
        recipe[k] = Path(cfg[k]).name if cfg.get(k) else None
    row = dict(run=folder.name, seed=cfg["seed"], parameters=cfg["parameters"],
               best_epoch=best["epoch"], stop_epoch=len(epochs),
               validation_hits=result["valid"]["hits"], validation_count=VALID,
               validation_percent=metric(result["valid"], VALID),
               events_sha256=hashlib.sha256(log).hexdigest())
    if held_out:
        row["test_hits"] = result["test"]["hits"]
        row["test_count"] = TEST
        row["test_percent"] = metric(result["test"], TEST)
    return row, recipe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("screen", "test"))
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--locked-config", type=Path, help="Preselected run directory with validation-only results")
    args = p.parse_args()
    held_out = args.mode == "test"
    pairs = [read_run(r, held_out) for r in args.runs]
    rows = [row for row, _ in pairs]
    summary = {"runs": rows}
    if held_out:
        if not args.locked_config or sorted(row["seed"] for row in rows) != [0, 1, 2]:
            p.error("Supply the locked calibration run and exactly seeds 0, 1, 2")
        _, locked = read_run(args.locked_config, False)
        if any(recipe != locked for _, recipe in pairs):
            raise ValueError("Final configuration differs from the locked calibration")
        for key in ("validation_percent", "test_percent"):
            values = [row[key] for row in rows]
            summary[key] = {"mean": mean(values), "sample_std": stdev(values)}
    else:
        rows.sort(key=lambda row: -row["validation_percent"])
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
