"""Select solely by splits 0–2, then lock the ten saved validation-selected weights."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def split_result(out, arm, i):
    return json.loads((out / arm / f"split_{i}.json").read_text())


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["select", "lock"])
parser.add_argument("out", type=Path)
parser.add_argument("--arms", nargs="+")
args = parser.parse_args()
selection = args.out / "selection.json"
if args.mode == "select":
    if not args.arms:
        parser.error("provide the prespecified candidates in tie-break order using --arms")
    scores = {arm: statistics.mean(split_result(args.out, arm, i)["val_pct"] for i in range(3))
              for arm in args.arms}
    winner = max(args.arms, key=scores.get)
    write(selection, dict(arm=winner, folds=[0, 1, 2], metric="mean validation accuracy (%)", scores=scores))
    print(winner)
else:
    winner = json.loads(selection.read_text())["arm"]
    rows = [split_result(args.out, winner, i) for i in range(10)]
    checksums = {str(i): hashlib.sha256((args.out / winner / f"split_{i}.pt").read_bytes()).hexdigest()
                 for i in range(10)}
    write(args.out / "lock.json", dict(arm=winner, config=rows[0]["config"], sha256=checksums,
          validation_pct=[r["val_pct"] for r in rows], seeds=[r["seed"] for r in rows],
          epochs=[r["best_epoch"] for r in rows]))
    print(winner, statistics.mean(r["val_pct"] for r in rows), statistics.stdev(r["val_pct"] for r in rows))
