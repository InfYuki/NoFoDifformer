"""Audit and plot completed one-factor validation sensitivity scans."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hyperparameters.analyze_search import (COLORS, DATASETS, LABELS, SPECTRAL,
                                            save_figure, style_axis, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = json.loads((args.input / "results.json").read_text())
    datasets = tuple(dict.fromkeys(row["dataset"] for row in rows))
    manifests = {dataset: json.loads((args.input / dataset / "manifest.json").read_text())
                 for dataset in datasets}
    audited = set()
    for dataset, manifest in manifests.items():
        if manifest["status"] != "complete":
            raise ValueError(f"Incomplete scan: {dataset}")
        for seed in manifest["split_seeds"]:
            subset = [row for row in rows if row["dataset"] == dataset and row["split_seed"] == seed]
            baseline = [row for row in subset if row["parameter"] == "baseline"]
            if len(baseline) != 1 or baseline[0]["config"] != manifest["anchor"]:
                raise ValueError(f"Missing/invalid baseline: {dataset}/{seed}")
            baseline = baseline[0]
            for parameter, values in manifest["grid"].items():
                points = [row for row in subset if row["parameter"] == parameter]
                if sorted(row["value"] for row in points) != sorted(values):
                    raise ValueError(f"Incomplete parameter grid: {dataset}/{seed}/{parameter}")
            for row in subset:
                if row["status"] != "complete" or row["test_evaluations"] != 0:
                    raise ValueError("Scan must use validation only")
                expected = dict(manifest["anchor"])
                if row["parameter"] != "baseline":
                    expected[row["parameter"]] = row["value"]
                if row["config"] != expected or row["common_initial_sha256"] != baseline["common_initial_sha256"]:
                    raise ValueError("Multiple parameters/common initial weights changed")
                row["val_accuracy_percent"] = 100 * row["val_accuracy"]
                row["delta_validation_pp"] = 100 * (row["val_accuracy"] - baseline["val_accuracy"])
                if row["checkpoint"] not in audited:
                    trial_path = args.input.joinpath(*Path(row["checkpoint"]).parts[-4:-1])
                    logs = [json.loads(line) for line in (trial_path / "train.jsonl").read_text().splitlines()]
                    best = min(logs, key=lambda item: item["val_loss"])
                    if (best["epoch"] != row["best_epoch"] or best["val_loss"] != row["val_loss"]
                            or best["val_accuracy"] != row["val_accuracy"] or len(logs) != row["epochs_ran"]):
                        raise ValueError(f"Invalid validation checkpoint: {trial_path}")
                    audited.add(row["checkpoint"])
    frame = pd.DataFrame(rows)
    estimates = []
    for (dataset, parameter, value), block in frame[frame.parameter != "baseline"].groupby(
            ["dataset", "parameter", "value"]):
        delta = block.delta_validation_pp.to_numpy()
        mean, sd = float(delta.mean()), float(delta.std(ddof=1))
        margin = float(stats.t.ppf(0.975, len(delta) - 1) * sd / np.sqrt(len(delta)))
        estimates.append({"dataset": dataset, "parameter": parameter, "value": float(value),
                          "n_splits": len(delta), "mean_delta_pp": mean, "sample_sd_delta_pp": sd,
                          "ci95_low_pp": mean - margin, "ci95_high_pp": mean + margin,
                          "mean_validation_percent": float(block.val_accuracy_percent.mean()),
                          "mean_spectral_trainable": float(block.spectral_trainable.mean())})
    estimates = pd.DataFrame(estimates)
    args.output.mkdir(parents=True)
    figures = args.output / "figures"
    figures.mkdir()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), layout="constrained")
    for ax, parameter in zip(axes.flat, SPECTRAL):
        for dataset in datasets:
            color = COLORS[DATASETS.index(dataset)]
            data = estimates[(estimates.dataset == dataset) & (estimates.parameter == parameter)].sort_values("value")
            x = np.arange(len(data))
            ax.plot(x, data.mean_delta_pp, color=color, marker="o", linewidth=1.7, label=dataset.title())
        ax.set_xticks(x, [f"{value:g}" for value in data.value])
        ax.set_xlabel(LABELS[parameter])
        ax.set_ylabel("Paired validation delta (pp)")
        ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8)
        style_axis(ax)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, frameon=False, loc="upper left")
    axes.flat[-1].text(0, 0.55, "One factor varied at a time\nIdentical common initial weights\nMean of three paired splits\nValidation only; delta to anchor", va="top", fontsize=11, linespacing=1.7)
    fig.suptitle("Controlled spectral hyperparameter sensitivity", fontsize=14)
    save_figure(fig, figures, "controlled_spectral_sensitivity")
    for dataset in datasets:
        fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.7), layout="constrained")
        for ax, parameter in zip(axes.flat, SPECTRAL):
            data = estimates[(estimates.dataset == dataset) & (estimates.parameter == parameter)].sort_values("value")
            x = np.arange(len(data))
            errors = np.vstack((data.mean_delta_pp - data.ci95_low_pp, data.ci95_high_pp - data.mean_delta_pp))
            ax.errorbar(x, data.mean_delta_pp, yerr=errors, color=COLORS[DATASETS.index(dataset)], marker="o", capsize=3)
            ax.set_xticks(x, [f"{value:g}" for value in data.value])
            ax.set_xlabel(LABELS[parameter])
            ax.set_ylabel("Paired validation delta (pp)")
            ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8)
            style_axis(ax)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0, 0.75, "Only one parameter changes\nWhiskers: 95% paired t intervals\nThree splits: exploratory precision", va="top", fontsize=11, linespacing=1.7)
        fig.suptitle(dataset.title() + ": controlled spectral sensitivity", fontsize=14)
        save_figure(fig, figures, f"controlled_sensitivity_{dataset}")
    keep = ("dataset", "split_seed", "parameter", "value", "val_accuracy_percent", "delta_validation_pp",
            "best_epoch", "epochs_ran", "spectral_trainable", "total_trainable", "training_seed", "common_initial_sha256")
    frame[list(keep)].to_csv(args.output / "controlled_raw_results.csv", index=False, encoding="utf-8-sig")
    estimates.to_csv(args.output / "controlled_estimates.csv", index=False, encoding="utf-8-sig")
    write_json(args.output / "audit.json", {"status": "passed", "actual_training_runs": len(audited),
               "descriptors_with_cached_baselines": len(rows), "test_evaluations": 0,
               "controlled_parameters": list(SPECTRAL), "manifests": manifests,
               "checks": ["full one-factor grids", "paired common initialization", "minimum-validation-loss checkpoints", "no test evaluation"]})
    lines = ["# 固定其他参数的谱超参数敏感性", "", "Cora、Pubmed、Texas 各使用 seeds 1、2、3 的三个配对划分。",
             "每个数据集的固定基准配置仅根据十个 Optuna 验证获选配置确定，不使用测试分数。",
             "每次只改变 K、N_f、L_K、Omega、delta_min 中一个参数，公共模块初值和训练 seed 在同一 split 内完全一致。",
             "报告验证准确率相对固定基准的百分点差值，不重新计算测试准确率。", "",
             "## 固定基准配置", ""]
    for dataset in datasets:
        lines.append(f"- {dataset.title()}：`{json.dumps(manifests[dataset]['anchor'], ensure_ascii=False, sort_keys=True)}`")
    lines += ["", "## 观测到的敏感性", "", "跨度为各取值平均配对差值的最大值减最小值。三个 split 的估计精度有限，不能凭均值排列宣称统计显著。", "",
              "| 数据集 | 参数 | 最低均值取值 | 最高均值取值 | 验证跨度 (pp) |", "|---|---|---:|---:|---:|"]
    for dataset in datasets:
        for parameter in SPECTRAL:
            block = estimates[(estimates.dataset == dataset) & (estimates.parameter == parameter)]
            low, high = block.loc[block.mean_delta_pp.idxmin()], block.loc[block.mean_delta_pp.idxmax()]
            lines.append(f"| {dataset.title()} | {parameter} | {low['value']:g} | {high['value']:g} | {high['mean_delta_pp']-low['mean_delta_pp']:.2f} |")
    lines += ["", "所有图均提供 PNG/PDF/SVG；原始分数、实际参数量和区间均在 CSV 中保存。",
              "这是指定基准附近的受控验证集扫描；基准由验证集选择，因此不能把该扫描当作新的无偏测试性能估计。",
              "基准取值在曲线上为零，是复用同一训练结果的定义，不是人工归零其他观测。",
              "增大 K、N_f 或 L_K 同时改变实际谱参数量；敏感性变化不能单独归因为函数形式。"]
    (args.output / "受控敏感性报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed controlled plots: {len(audited)} distinct runs", flush=True)


if __name__ == "__main__":
    main()
