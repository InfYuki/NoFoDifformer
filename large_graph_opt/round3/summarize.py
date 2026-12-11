"""Export one row per completed training and verify its archived checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted((args.archive / "results").glob("*/*/training.json")):
        train = json.loads(path.read_text())
        directory = path.parent
        report = directory / "official_validation.json"
        if not report.exists():
            report = directory / "development.json"
        scores = json.loads(report.read_text())
        checksum = hashlib.sha256()
        with (directory / "checkpoint.pt").open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(block)
        digest = checksum.hexdigest()
        if digest != scores["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {directory}")
        row = {key: train[key] for key in
               ("dataset", "unit", "seed", "arm", "preset", "best_epoch", "epochs",
                "budget", "parameters")}
        row["precision"] = train.get("precision", "unrecorded")
        row.update(phase=directory.parent.name, checkpoint_sha256=digest, **train["resources"])
        row.update({f"score_{key}": scores["score"][key]
                    for key in ("correct", "total", "accuracy", "ce", "macro_recall")})
        test = directory / "official_test.json"
        row.update({f"test_{key}": json.loads(test.read_text())["test"][key] if test.exists() else ""
                    for key in ("correct", "total", "accuracy")})
        rows.append(row)
    if not rows:
        raise SystemExit("No completed training results")
    with (args.archive / "training_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"verified_checkpoints": len(rows), "official_tests": sum(
        bool(row["test_total"]) for row in rows)}))


if __name__ == "__main__":
    main()
