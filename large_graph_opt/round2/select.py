"""Evaluate the registered development gate from complete paired run records."""
import argparse
import json
from pathlib import Path
from statistics import mean


DATASETS = {"roman-empire": 3, "ogbn-arxiv": 2}
CANDIDATES = ("layer_affine", "structure_dropout", "quadratic")
ARMS = ("baseline", "affine_only", "frozen_freq", *CANDIDATES)


def select(root, followup=None):
    extra = ("bounded_lambda", "fixed_lambda", "second_off") if followup else ()
    rows = {}
    for dataset, units in DATASETS.items():
        rows[dataset] = {}
        for arm in (*ARMS, *extra):
            records = []
            for unit in range(units):
                path = (followup if arm in extra else root) / dataset / arm / str(unit) / "development.json"
                record = json.loads(path.read_text())
                if arm != "baseline":
                    base = rows[dataset]["baseline"][unit]
                    if record["partitions"] != base["partitions"]:
                        raise ValueError(f"Unpaired development partitions in {path}")
                records.append(record)
            rows[dataset][arm] = records
    comparison = {}
    for arm in (*ARMS[1:], *extra):
        differences = {}
        for dataset, groups in rows.items():
            differences[dataset] = [
                100 * (result["score"]["accuracy"] - baseline["score"]["accuracy"])
                for result, baseline in zip(groups[arm], groups["baseline"])
            ]
        means = {dataset: mean(delta) for dataset, delta in differences.items()}
        comparison[arm] = dict(paired_delta_pp=differences, dataset_mean_pp=means,
                               pooled_pp=mean(means.values()))
    eligible = [arm for arm in (*CANDIDATES, *extra) if comparison[arm]["pooled_pp"] >= .20
                and min(comparison[arm]["dataset_mean_pp"].values()) >= -.10]
    eligible.sort(key=lambda arm: (-comparison[arm]["pooled_pp"], arm == "quadratic"))
    return dict(comparisons=comparison, official_validation_candidates=eligible[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    print(json.dumps(select(args.root, args.followup), indent=2))
