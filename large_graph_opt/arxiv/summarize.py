"""Collect completed runs without loading weights or inspecting held-out labels."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fields = ["tag", "mode", "standardize", "seed", "width", "depth", "dropout", "feature_dropout",
              "lr", "decay", "epochs", "patience", "epochs_run", "epoch_best", "validation_pct",
              "parameters", "elapsed_seconds"]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for file in sorted(args.results.glob("*/result.json")):
            cfg = json.loads((file.parent / "config.json").read_text())
            res = json.loads(file.read_text())
            row = {name: cfg.get(name) for name in fields}
            row.update(standardize=cfg.get("standardize", False), epochs_run=res["epochs"],
                       epoch_best=res["epoch_best"], validation_pct=100*res["validation"],
                       parameters=res["parameters"], elapsed_seconds=res["elapsed"])
            writer.writerow(row)


if __name__ == "__main__":
    main()
