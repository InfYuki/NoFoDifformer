"""Summarize a completed validation sweep and compare confirmation folds with the archive."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

p = argparse.ArgumentParser()
p.add_argument("--results", type=Path, required=True)
p.add_argument("--baseline-replays", type=Path, required=True)
p.add_argument("--destination", type=Path, required=True)
a = p.parse_args()
arm = json.loads((a.results / "lock.json").read_text())["arm"]
rows = [json.loads(f.read_text()) for f in sorted(a.results.glob("*/split_*.json"))]


def describe(values):
    return {"n": len(values), "mean": mean(values), "sample_std": stdev(values)}


with (a.destination / "validation_runs.csv").open("w", newline="") as f:
    columns = ["arm", "split", "seed", "epochs", "best_epoch", "parameters", "correct", "n", "val_pct", "min_loss"]
    w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
chosen = sorted([r for r in rows if r["arm"] == arm], key=lambda r:r["split"])
if [r["split"] for r in chosen] != list(range(10)):
    raise ValueError("expected all ten official splits for the validation-selected config")
base = [json.loads((a.baseline_replays / f"full_hidden-{i}.json").read_text())["valid"]*100 for i in range(10)]
delta = [r["val_pct"]-b for r,b in zip(chosen,base)]
out = dict(selected=arm, num_training_runs=len(rows),
           screening={name:describe([r["val_pct"] for r in rows if r["arm"]==name and r["split"]<3])
                      for name in sorted({r["arm"] for r in rows})},
           ten_splits=describe([r["val_pct"] for r in chosen]), confirmation=describe([r["val_pct"] for r in chosen[3:]]),
           historical_full_hidden=describe(base), historical_confirmation=describe(base[3:]),
           paired_validation_delta_vs_historical=describe(delta), confirmation_delta_vs_historical=describe(delta[3:]))
(a.destination / "summary.json").write_text(json.dumps(out, indent=2)+"\n")
print(json.dumps(out, indent=2))
