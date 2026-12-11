"""Rank the registered official validation runs without reading test scores."""
import argparse
import json
from pathlib import Path
from statistics import mean


def confirm(root, candidates):
    results = {}
    for candidate in candidates:
        comparisons = {}
        for dataset, count in (("roman-empire", 10), ("ogbn-arxiv", 3)):
            def scores(arm):
                return [json.loads((root / dataset / arm / str(unit) /
                                    "official_validation.json").read_text())["training"]["valid"]
                        for unit in range(count)]
            delta = [100 * (a - b) for a, b in zip(scores(candidate), scores("baseline"))]
            comparisons[dataset] = dict(delta_pp=delta, mean_pp=mean(delta), improved=sum(x > 0 for x in delta))
        roman, arxiv = comparisons["roman-empire"], comparisons["ogbn-arxiv"]
        pooled = mean([roman["mean_pp"], arxiv["mean_pp"]])
        severe = any(min(record["delta_pp"]) < -1 for record in comparisons.values())
        results[candidate] = dict(comparisons=comparisons, pooled_pp=pooled, needs_review=severe,
                                  passes=pooled >= .20 and min(roman["mean_pp"], arxiv["mean_pp"]) > 0
                                  and roman["improved"] >= 7 and arxiv["improved"] >= 2 and not severe)
    passing = [arm for arm, record in results.items() if record["passes"]]
    passing.sort(key=lambda arm: -results[arm]["pooled_pp"])
    return dict(candidates=results, winner=passing[0] if passing else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("candidate", nargs="*")
    args = parser.parse_args()
    print(json.dumps(confirm(args.root, args.candidate), indent=2))
