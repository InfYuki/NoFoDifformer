"""Plot phase coverage, spectral responses and measured optimizer updates."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.audit.suffix == ".gz" else open
    with opener(args.audit, "rt", encoding="utf-8") as handle:
        runs = json.load(handle)["runs"]
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.3), constrained_layout=True)
    for index, dataset in enumerate(("roman-empire", "ogbn-arxiv")):
        phase, response, step = axes[index]
        for arm, color, name in (("baseline", "#21618c", "Original coordinate"),
                                 ("s3", "#ac421c", "Rescaled coordinate")):
            row = next(item for item in runs if item["dataset"] == dataset and item["arm"] == arm
                       and item["unit"] == 0 and item["seed"] == 42)
            initial, best = (row["spectral"][key] for key in ("initial", "best"))
            span = np.ptp(np.asarray(initial["phase"][0]), axis=1).max(axis=-1)
            phase.plot([1, 2, 3], span, "o-", color=color, label=name)
            for snapshot, linestyle in ((initial, ":"), (best, "-")):
                response.plot(range(1, len(snapshot["response"]) + 1), snapshot["response"],
                              linestyle, color=color)
            trace = row["representative_trace"]
            for key, linestyle in (("ce_grad_l2", ":"), ("update_l2", "-")):
                values = [max((p[key] for p in epoch["frequency"].values()), default=0) for epoch in trace]
                step.plot([e["epoch"] for e in trace], np.maximum(values, 1e-20),
                          linestyle, color=color, alpha=.9)
        phase.set(title=f"{dataset} · initial phase span", xlabel="Power order", ylabel="Radians", yscale="log")
        phase.set_xticks([1, 2, 3])
        response.set(title="Spectral response · initial dotted, best solid", xlabel="Mode index", ylabel="Response")
        step.set(title="Frequency gradient dotted, Adam update solid", xlabel="Epoch", ylabel="L2 norm", yscale="log")
        phase.legend(frameon=False, fontsize=8)
        for ax in (phase, response, step):
            ax.grid(alpha=.22)
    figure.suptitle("Spectral diagnostics on development unit 0, seed 42")
    figure.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
