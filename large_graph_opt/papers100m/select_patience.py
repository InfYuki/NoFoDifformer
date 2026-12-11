"""Select the shortest early-stopping patience supported by both validation pilots."""
import argparse
import hashlib
import json
from pathlib import Path


PATIENCES = (5, 10, 20, 40)


def replay(hits_by_epoch, patience):
    best_hits, best_epoch = -1, 0
    for epoch, hits in enumerate(hits_by_epoch, 1):
        if hits > best_hits:
            best_hits, best_epoch = hits, epoch
        if epoch - best_epoch >= patience:
            break
    return dict(best_hits=best_hits, best_epoch=best_epoch, stop_epoch=epoch)


def summarize(path):
    config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    if config["patience"] != max(PATIENCES) or not config["skip_test"]:
        raise ValueError(f"Expected a validation-only patience-40 pilot at {path}")
    content = path.read_bytes()
    hits_by_epoch = []
    count = None
    result = None
    for line in content.splitlines():
        row = json.loads(line)
        if result is not None:
            raise ValueError(f"Additional records after final result in {path}")
        if row["event"] == "epoch":
            val = row["valid"]
            if count is None:
                count = val["count"]
            if (row["epoch"] != len(hits_by_epoch) + 1 or not row["full_epoch"]
                    or count <= 0 or val["count"] != count or not 0 <= val["hits"] <= count):
                raise ValueError(f"Inconsistent validation curve at {path}, epoch {row['epoch']}")
            hits_by_epoch.append(val["hits"])
        elif row["event"] == "result":
            result = row
    if not hits_by_epoch or result is None or "test" in result:
        raise ValueError(f"Expected completed, validation-only epochs in {path}")
    runs = {p: replay(hits_by_epoch, p) for p in PATIENCES}
    reference = runs[max(PATIENCES)]
    if (reference["stop_epoch"] != len(hits_by_epoch) or result["stop_epoch"] != len(hits_by_epoch)
            or result["best_epoch"] != reference["best_epoch"]
            or result["valid"]["hits"] != reference["best_hits"]):
        raise ValueError(f"Patience-40 replay disagrees with recorded pilot at {path}")
    for row in runs.values():
        lost = reference["best_hits"] - row["best_hits"]
        row.update(validation_accuracy_percent=100 * row["best_hits"] / count,
                   gap_percentage_points=100 * lost / count,
                   within_tolerance=1000 * lost <= count)
    return dict(seed=config["seed"], source=str(path), events_sha256=hashlib.sha256(content).hexdigest(),
                validation_nodes=count, replay=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.pilot) != 2:
        parser.error("Supply two --pilot paths")
    pilots = [summarize(path) for path in args.pilot]
    if pilots[0]["seed"] == pilots[1]["seed"]:
        parser.error("The pilot seeds must differ")
    selected = next(p for p in PATIENCES if all(pilot["replay"][p]["within_tolerance"] for pilot in pilots))
    report = dict(reference_patience=max(PATIENCES), tolerance_percentage_points=0.1,
                  selected_patience=selected, candidates=PATIENCES, pilots=pilots)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(selected)


if __name__ == "__main__":
    main()
