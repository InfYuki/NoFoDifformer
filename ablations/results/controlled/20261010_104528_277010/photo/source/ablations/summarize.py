"""Validate ten paired splits; export main/supplement tables and paired statistics."""

import argparse
import csv
import json
import math

import numpy as np
from scipy import stats

from ablations.models import VARIANTS
from ablations.protocol import DATASETS, resolve, write_json

COMPARISONS = [("learned_initial", "fixed_harmonic"),
               ("learned_initial", "frozen_initial"),
               ("learned_harmonic", "fixed_harmonic")]


def csv_file(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Run directories or a common parent")
    parser.add_argument("--output", required=True, help="Fresh report directory")
    parser.add_argument("--protocol", choices=("controlled", "retuned"), default="controlled")
    parser.add_argument("--allow-incomplete", action="store_true", help="Leave incomplete cells pending; never average partial cells")
    args = parser.parse_args()
    output = resolve(args.output)
    if output.exists():
        raise FileExistsError(output)
    paths = sorted({p for root in args.input for p in resolve(root).rglob("result.json")})
    groups = {}
    flat = []
    source_hash = None
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["protocol"] != args.protocol:
            continue
        if (row["status"] != "complete" or row["test_evaluations"] != 1
                or not math.isfinite(row["test_accuracy"]) or not 0 <= row["test_accuracy"] <= 1):
            raise ValueError(f"Invalid run: {path}")
        if source_hash is None:
            source_hash = row["source_sha256"]
        elif source_hash != row["source_sha256"]:
            raise ValueError("Mixed source versions cannot enter one comparison table")
        manifest = json.loads((path.parents[2] / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "complete":
            raise ValueError(f"Incomplete/failed experiment: {path.parents[2]}")
        row["epoch_limit"] = manifest["epoch"]
        row["patience"] = manifest["patience"]
        row["matched_layers"] = manifest["matched_layers"]
        row["candidate_budget"] = len(manifest["candidates"])
        row["candidate_list"] = manifest["candidates"]
        row["environment"] = {name: manifest[name] for name in
                              ("python", "torch", "numpy", "platform", "cuda", "device_name")}
        key = (row["dataset"], row["variant"])
        seed = row["split_seed"]
        if seed in groups.setdefault(key, {}):
            raise ValueError(f"Duplicate result for {key}, seed {seed}")
        groups[key][seed] = row
        flat.append(row)
    if not flat:
        raise ValueError("No matching results found")
    expected = set(range(1, 11))
    incomplete = []
    for dataset in DATASETS:
        dataset_rows = [row for row in flat if row["dataset"] == dataset]
        fixed_fields = ["data_sha256", "epoch_limit", "patience", "matched_layers",
                        "candidate_budget", "candidate_list", "environment"]
        if args.protocol == "controlled":
            fixed_fields.append("config")
        for row in dataset_rows[1:]:
            if any(row[name] != dataset_rows[0][name] for name in fixed_fields):
                raise ValueError(f"Settings changed across splits: {dataset}")
        # Every variant of a split must have exactly the same data/split/training seed.
        for seed in expected:
            paired = [groups[(dataset, v)][seed] for v in VARIANTS
                      if seed in groups.get((dataset, v), {})]
            if not paired:
                continue
            fields = ["data_sha256", "split_sha256", "training_seed", "epoch_limit", "patience",
                      "matched_layers", "candidate_budget", "candidate_list", "environment"]
            if args.protocol == "controlled":
                fields += ["config", "common_initial_sha256"]
            for row in paired[1:]:
                if any(row[name] != paired[0][name] for name in fields):
                    raise ValueError(f"Unpaired protocol/config/initialization: {dataset}, seed {seed}")
        for variant in VARIANTS:
            seeds = set(groups.get((dataset, variant), {}))
            if seeds - expected:
                raise ValueError(f"Publication table requires seeds 1..10: {dataset}/{variant}")
            if seeds != expected:
                incomplete.append(f"{dataset}/{variant}: {sorted(seeds)}")
    if incomplete and not args.allow_incomplete:
        raise ValueError("Incomplete ten-split table:\n" + "\n".join(incomplete))
    output.mkdir(parents=True)
    table, summary = [], []
    for variant, title in VARIANTS.items():
        cells = {"Variant": title}
        for dataset in DATASETS:
            runs = groups.get((dataset, variant), {})
            if set(runs) != expected:
                cells[dataset.title()] = r"\pending"
                continue
            scores = np.array([runs[s]["test_accuracy"] * 100 for s in sorted(expected)])
            cells[dataset.title()] = f"{scores.mean():.2f} +/- {scores.std(ddof=1):.2f}"
            margin = stats.t.ppf(0.975, 9) * scores.std(ddof=1) / np.sqrt(10)
            summary.append({"variant": variant, "dataset": dataset, "n": 10,
                            "mean_percent": float(scores.mean()), "sample_sd_percent": float(scores.std(ddof=1)),
                            "ci95_low_percent": float(scores.mean() - margin),
                            "ci95_high_percent": float(scores.mean() + margin)})
        table.append(cells)
    csv_file(output / "accuracy_table.csv", table)
    write_json(output / "summary.json", {"protocol": args.protocol, "cells": summary,
        "incomplete": incomplete, "unit": "percent; mean +/- sample SD (ddof=1)"})
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{" + ("Controlled ablations" if args.protocol == "controlled" else "Separately retuned ablations")
             + r" (accuracy in \%, ten paired splits; mean $\pm$ sample SD).}",
             r"\label{tab:" + args.protocol + r"}", r"\begin{tabular}{lcccccc}", r"\toprule",
             "Variant & Cora & Citeseer & Pubmed & Photo & Actor & Texas " + r"\\", r"\midrule"]
    for row in table:
        lines.append(" & ".join(value.replace("+/-", r"$\pm$") for value in row.values()) + " " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (output / "accuracy_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    parameter_fields = ("dataset", "variant", "split_seed", "trial", "spectral_trainable",
                        "spectral_total", "total_trainable", "total_parameters", "L_K", "K", "N_f",
                        "reference_spectral_trainable", "common_initial_sha256")
    csv_file(output / "parameters_per_split.csv", [{k: r[k] for k in parameter_fields} for r in flat])
    write_json(output / "selected_configs.json", [{"dataset": r["dataset"], "variant": r["variant"],
                "split_seed": r["split_seed"], "config": r["config"],
                "mlp_architecture": r["mlp_architecture"]} for r in flat])
    paired_stats = []
    for left, right in COMPARISONS:
        family = []
        for dataset in DATASETS:
            a, b = groups.get((dataset, left), {}), groups.get((dataset, right), {})
            if set(a) != expected or set(b) != expected:
                continue
            differences = np.array([100 * (a[s]["test_accuracy"] - b[s]["test_accuracy"])
                                    for s in sorted(expected)])
            mean, sd = float(differences.mean()), float(differences.std(ddof=1))
            margin = float(stats.t.ppf(0.975, 9) * sd / np.sqrt(10))
            p = (1.0 if mean == 0 else 0.0) if sd == 0 else float(stats.ttest_1samp(differences, 0).pvalue)
            family.append({"comparison": f"{left} - {right}", "dataset": dataset, "n": 10,
                "mean_difference_pp": mean, "sample_sd_pp": sd,
                "ci95_low_pp": mean - margin, "ci95_high_pp": mean + margin,
                "p_two_sided": p, "differences_pp": differences.tolist()})
        # Holm across six datasets; unavailable datasets remain in the planned family.
        last = 0.0
        for rank, row in enumerate(sorted(family, key=lambda r: r["p_two_sided"])):
            last = max(last, min(1.0, (len(DATASETS) - rank) * row["p_two_sided"]))
            row["p_holm_six_datasets"] = last
        paired_stats.extend(family)
    write_json(output / "paired_statistics.json", paired_stats)


if __name__ == "__main__":
    main()
