"""Explore validation-score sensitivity from frozen random-search records.

This is observational search analysis, not a controlled one-factor ablation.
Test scores never enter association estimates or model fitting.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
FIELDS = ("nlayer", "k", "num_layers", "num_freq", "Omega", "delta_min", "hidden_dim",
          "dim", "nheads", "lr", "weight_decay", "feat_dropout", "tran_dropout", "prop_dropout")
SPECTRAL = ("k", "num_freq", "num_layers", "Omega", "delta_min")
LABELS = {"nlayer": "Transformer depth", "k": "$K$", "num_layers": "$L_K$",
          "num_freq": "$N_f$", "Omega": "$\\Omega$", "delta_min": "$\\Delta_{min}$",
          "hidden_dim": "Feature width", "dim": "dim (inactive*)", "nheads": "Heads",
          "lr": "Learning rate", "weight_decay": "Weight decay",
          "feat_dropout": "Feature dropout", "tran_dropout": "Attention/FFN dropout",
          "prop_dropout": "Propagation dropout"}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
MARKERS = ("o", "s", "^", "D", "v", "P")
SHORT_LABELS = ("depth", "$K$", "$L_K$", "$N_f$", "$\\Omega$", "$\\Delta_{min}$",
                "$H$", "dim*", "heads", "lr", "wd", "$p_{feat}$", "$p_{tran}$", "$p_{prop}$")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records(root, allow_incomplete):
    records, selected, manifests, inventory = [], [], {}, []
    required = set(range(1, 11))
    for dataset in DATASETS:
        directory = root / dataset
        if not (directory / "manifest.json").is_file():
            inventory.append({"dataset": dataset, "status": "missing", "trials": 0, "selected_splits": 0})
            if allow_incomplete:
                continue
            raise FileNotFoundError(directory / "manifest.json")
        manifest = json.loads((directory / "manifest.json").read_text())
        manifests[dataset] = manifest
        expected = manifest["trials_per_split"]
        total, selected_count = 0, 0
        for seed in sorted(required):
            split = directory / f"split_{seed:02d}"
            log = split / "search_trials.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
            total += len(rows)
            candidates_path = split / "search_candidates.json"
            candidates = json.loads(candidates_path.read_text()) if candidates_path.is_file() else []
            if not allow_incomplete:
                if (len(rows) != expected or [r["trial"] for r in rows] != list(range(expected))
                        or len(candidates) != expected):
                    raise ValueError(f"Incomplete/duplicate trial list: {split}")
                if any(r["status"] != "complete" for r in rows):
                    raise ValueError(f"Failed trials must be inspected before analysis: {split}")
            for row in rows:
                if row["trial"] >= len(candidates) or row["config"] != candidates[row["trial"]]:
                    raise ValueError(f"Actual trial differs from frozen candidate: {split}")
                if row["status"] != "complete":
                    continue
                if (not math.isfinite(row["val_accuracy"]) or not 0 <= row["val_accuracy"] <= 1
                        or not math.isfinite(row["val_loss"])):
                    raise ValueError(f"Invalid validation metrics: {split}")
                records.append({"dataset": dataset, "split_seed": seed,
                                "trial": row["trial"], "training_seed": row["seed"],
                                "val_accuracy_percent": 100 * row["val_accuracy"],
                                "val_loss": row["val_loss"], "best_epoch": row["best_epoch"],
                                "epochs_ran": row["epochs_ran"], "train_seconds": row["train_seconds"],
                                "parameters": row["parameters"], **row["config"]})
            winner_path = split / "selected_result.json"
            if winner_path.is_file():
                winner = json.loads(winner_path.read_text())
                expected_winner = max((r for r in rows if r["status"] == "complete"),
                                      key=lambda r: (r["val_accuracy"], -r["val_loss"], -r["trial"]))
                if winner["trial"] != expected_winner["trial"] or winner["config"] != expected_winner["config"]:
                    raise ValueError(f"Winner was not validation-selected: {split}")
                selected.append({"dataset": dataset, "split_seed": seed,
                                 "trial": winner["trial"], "val_accuracy_percent": 100 * winner["val_accuracy"],
                                 "test_accuracy_percent": 100 * winner["test_accuracy"], **winner["config"]})
                selected_count += 1
            elif not allow_incomplete:
                raise FileNotFoundError(winner_path)
        inventory.append({"dataset": dataset, "status": "complete" if total == 10 * expected and selected_count == 10 else "partial",
                          "trials": total, "selected_splits": selected_count, "trials_per_split": expected})
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No completed search trials")
    # Prevent pooling source/space/budget differences as though they were one experiment.
    reference = next(iter(manifests.values()))
    for dataset, manifest in manifests.items():
        for key in ("model", "attention", "trials_per_split", "split_seeds", "search_seed", "epoch", "patience", "torch"):
            if manifest[key] != reference[key]:
                raise ValueError(f"Different search protocol for {dataset}: {key}")
        for source in ("scripts/tune_nofo.py", "models/model_DTGFKAN.py", "utils.py"):
            if manifest["sha256"][source] != reference["sha256"][source]:
                raise ValueError(f"Different model/trainer source: {dataset}/{source}")
    # Baseline per split removes differences in split difficulty from marginal plots.
    frame["within_split_delta_pp"] = frame["val_accuracy_percent"] - frame.groupby(
        ["dataset", "split_seed"])["val_accuracy_percent"].transform("mean")
    return frame, pd.DataFrame(selected), manifests, inventory


def marginal_estimates(frame):
    rows = []
    for dataset in DATASETS:
        subset = frame[frame.dataset == dataset]
        if subset.empty:
            continue
        for parameter in FIELDS:
            for value in sorted(subset[parameter].unique()):
                data = subset[subset[parameter] == value]
                per_split = data.groupby("split_seed")["within_split_delta_pp"].mean().to_numpy()
                n = len(per_split)
                mean = float(per_split.mean())
                sd = float(per_split.std(ddof=1)) if n > 1 else 0.0
                margin = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
                rows.append({"dataset": dataset, "parameter": parameter, "value": float(value),
                             "mean_delta_pp": mean, "sample_sd_split_means_pp": sd,
                             "ci95_low_pp": mean - margin if margin is not None else None,
                             "ci95_high_pp": mean + margin if margin is not None else None,
                             "n_splits": n, "n_trials": len(data)})
    return pd.DataFrame(rows)


def permutation_association(frame, seed, repeats):
    rows, folds = [], []
    for dataset in DATASETS:
        subset = frame[frame.dataset == dataset].reset_index(drop=True)
        if subset.empty:
            continue
        x = pd.get_dummies(subset[list(FIELDS)].astype(str), prefix_sep="::", dtype=float)
        groups = {parameter: [i for i, name in enumerate(x.columns) if name.startswith(parameter + "::")]
                  for parameter in FIELDS}
        array = x.to_numpy()
        y = subset["within_split_delta_pp"].to_numpy()
        split_ids = subset.split_seed.to_numpy()
        for split in sorted(np.unique(split_ids)):
            training = split_ids != split
            testing = ~training
            model = RandomForestRegressor(n_estimators=128, min_samples_leaf=4,
                                          max_features=0.8, random_state=seed + int(split), n_jobs=1)
            model.fit(array[training], y[training])
            test_x, test_y = array[testing], y[testing]
            base_mae = float(mean_absolute_error(test_y, model.predict(test_x)))
            folds.append({"dataset": dataset, "held_out_split": int(split), "model_mae_pp": base_mae,
                          "zero_baseline_mae_pp": float(np.mean(np.abs(test_y))), "test_trials": len(test_y)})
            rng = np.random.RandomState(seed + int(split))
            permutations = [rng.permutation(len(test_y)) for _ in range(repeats)]
            for parameter, columns in groups.items():
                shuffled = np.tile(test_x, (repeats, 1))
                for repeat, permutation in enumerate(permutations):
                    block = shuffled[repeat * len(test_y):(repeat + 1) * len(test_y)]
                    block[:, columns] = test_x[permutation][:, columns]
                predicted = model.predict(shuffled).reshape(repeats, len(test_y))
                errors = np.mean(np.abs(predicted - test_y[None, :]), axis=1) - base_mae
                rows.append({"dataset": dataset, "parameter": parameter, "held_out_split": int(split),
                             "delta_mae_pp": float(np.mean(errors)), "repeats": repeats})
        print(f"Permutation analysis completed: {dataset}", flush=True)
    folds_frame = pd.DataFrame(rows)
    summary = folds_frame.groupby(["dataset", "parameter"], sort=False).agg(
        mean_delta_mae_pp=("delta_mae_pp", "mean"),
        sample_sd_across_folds_pp=("delta_mae_pp", "std"), n_folds=("delta_mae_pp", "count")).reset_index()
    return summary, folds_frame, pd.DataFrame(folds)


def save_figure(fig, output, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=240, bbox_inches="tight")
    # A second, physically sized version keeps text readable at double-column width.
    fig.set_size_inches(7.2, 3.4 if name == "predictive_association_heatmap" else 4.8)
    for text in fig.findobj(matplotlib.text.Text):
        text.set_fontsize(max(7.5, min(10, text.get_fontsize() * 0.8)))
    for axis in fig.axes:
        for line in axis.lines:
            line.set_linewidth(min(line.get_linewidth(), 1.3))
            line.set_markersize(min(line.get_markersize(), 3.5))
    if name == "predictive_association_heatmap":
        fig.axes[0].set_xticks(np.arange(len(FIELDS)), SHORT_LABELS, rotation=35, ha="right")
        fig.axes[0].set_title("Validation-score predictive associations", fontsize=9)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}_paper.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_marginals(estimates, output):
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.0), layout="constrained")
    for ax, parameter in zip(axes.flat, SPECTRAL):
        for dataset, color, marker in zip(DATASETS, COLORS, MARKERS):
            data = estimates[(estimates.dataset == dataset) & (estimates.parameter == parameter)].sort_values("value")
            if data.empty:
                continue
            values = sorted(estimates[estimates.parameter == parameter].value.unique())
            positions = [values.index(value) for value in data.value]
            ax.plot(positions, data.mean_delta_pp, marker=marker, color=color,
                    linewidth=1.7, markersize=5, label=dataset.title())
        values = sorted(estimates[estimates.parameter == parameter].value.unique())
        ax.set_xticks(range(len(values)), [f"{value:g}" for value in values])
        ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8)
        ax.set_xlabel(LABELS[parameter])
        ax.set_ylabel("Within-split validation delta (pp)")
        style_axis(ax)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle("Spectral hyperparameter associations in random search", fontsize=14)
    save_figure(fig, output, "spectral_associations_overview")
    for dataset, color in zip(DATASETS, COLORS):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
        for ax, parameter in zip(axes.flat, SPECTRAL):
            data = estimates[(estimates.dataset == dataset) & (estimates.parameter == parameter)].sort_values("value")
            if data.empty:
                continue
            x = np.arange(len(data))
            error = np.vstack((data.mean_delta_pp - data.ci95_low_pp, data.ci95_high_pp - data.mean_delta_pp)).astype(float)
            ax.errorbar(x, data.mean_delta_pp, yerr=error, color=color, marker="o", capsize=3, linewidth=1.5)
            ax.set_xticks(x, [f"{v:g}" for v in data.value])
            ax.set_xlabel(LABELS[parameter])
            ax.set_ylabel("Validation delta (pp)")
            ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8)
            style_axis(ax)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0.05, 0.65, "Points: equal-weight split means\nWhiskers: 95% t intervals\nOther settings vary across trials\nAssociation, not isolated causal effect", va="top", fontsize=11, linespacing=1.7)
        fig.suptitle(dataset.title() + ": spectral associations in random search", fontsize=14)
        save_figure(fig, output, f"spectral_associations_{dataset}")


def plot_importance(importance, quality, output):
    pivot = importance.pivot(index="dataset", columns="parameter", values="mean_delta_mae_pp").reindex(index=DATASETS, columns=FIELDS)
    values = pivot.to_numpy()
    bound = max(float(np.nanmax(np.abs(values))), 1e-3)
    fig, ax = plt.subplots(figsize=(15.5, 4.8), layout="constrained")
    image = ax.imshow(values, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(np.arange(len(FIELDS)), [LABELS[p] for p in FIELDS], rotation=35, ha="right")
    average_quality = quality.groupby("dataset")[["model_mae_pp", "zero_baseline_mae_pp"]].mean()
    weak = {dataset for dataset, row in average_quality.iterrows()
            if row.model_mae_pp >= row.zero_baseline_mae_pp}
    ax.set_yticks(np.arange(len(DATASETS)), [d.title() + (" (weak fit)" if d in weak else "") for d in DATASETS])
    for i in range(len(DATASETS)):
        for j in range(len(FIELDS)):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center",
                        color="white" if abs(values[i, j]) > bound * 0.6 else "black", fontsize=8)
    fig.colorbar(image, ax=ax, label="Held-out-split MAE increase after permutation (pp)", shrink=0.9)
    ax.set_title("Predictive parameter associations (leave-one-split-out random forest)")
    save_figure(fig, output, "predictive_association_heatmap")


def plot_convergence(frame, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), layout="constrained")
    for ax, dataset, color in zip(axes.flat, DATASETS, COLORS):
        data = frame[frame.dataset == dataset]
        if data.empty:
            continue
        pivot = data.pivot(index="trial", columns="split_seed", values="val_accuracy_percent").sort_index().cummax()
        x, mean, sd = pivot.index.to_numpy() + 1, pivot.mean(axis=1).to_numpy(), pivot.std(axis=1).to_numpy()
        ax.plot(x, mean, color=color, linewidth=2)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.17)
        ax.set_title(dataset.title())
        ax.set_xlabel("Evaluated candidates")
        ax.set_ylabel("Best validation accuracy (%)")
        style_axis(ax)
    fig.suptitle("Search progress: mean best validation accuracy +/- split SD", fontsize=14)
    save_figure(fig, output, "validation_search_progress")


def plot_joint(frame, output):
    all_rows = []
    for first in ("k", "num_layers"):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5), layout="constrained")
        panels = []
        xvalues, yvalues = sorted(frame.num_freq.unique()), sorted(frame[first].unique())
        for dataset in DATASETS:
            data = frame[frame.dataset == dataset]
            matrix = np.full((len(yvalues), len(xvalues)), np.nan)
            counts = np.zeros(matrix.shape, dtype=int)
            for (a, b), block in data.groupby([first, "num_freq"]):
                means = block.groupby("split_seed").within_split_delta_pp.mean()
                i, j = yvalues.index(a), xvalues.index(b)
                matrix[i, j], counts[i, j] = means.mean(), len(block)
                all_rows.append({"dataset": dataset, "first_parameter": first, "first_value": int(a),
                                 "N_f": int(b), "mean_delta_pp": float(means.mean()),
                                 "n_splits": len(means), "n_trials": len(block)})
            panels.append((matrix, counts))
        bound = max(max(float(np.nanmax(np.abs(m))) for m, _ in panels if np.isfinite(m).any()), 1e-3)
        for ax, dataset, (matrix, counts) in zip(axes.flat, DATASETS, panels):
            image = ax.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
            ax.set_xticks(range(len(xvalues)), xvalues)
            ax.set_yticks(range(len(yvalues)), yvalues)
            ax.set_xlabel("$N_f$")
            ax.set_ylabel(LABELS[first])
            ax.set_title(dataset.title())
            for i in range(len(yvalues)):
                for j in range(len(xvalues)):
                    if counts[i, j]:
                        ax.text(j, i, f"{matrix[i,j]:+.1f}\nn={counts[i,j]}", ha="center", va="center", fontsize=8,
                                color="white" if abs(matrix[i, j]) > bound * 0.6 else "black")
        fig.colorbar(image, ax=list(axes.flat), label="Within-split validation delta (pp)", shrink=0.85)
        fig.suptitle("Joint search association: " + LABELS[first] + " and $N_f$ (n = trial count)", fontsize=14)
        save_figure(fig, output, f"joint_{first}_num_freq")
    return pd.DataFrame(all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Root containing six dataset search directories")
    parser.add_argument("--output", type=Path, required=True, help="Fresh report directory")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--permutation-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frame, selected, manifests, inventory = load_records(args.input.resolve(), args.allow_incomplete)
    args.output.mkdir(parents=True)
    figures = args.output / "figures"
    figures.mkdir()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "legend.fontsize": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    estimates = marginal_estimates(frame)
    importance, importance_folds, quality = permutation_association(frame, args.seed, args.permutation_repeats)
    plot_marginals(estimates, figures)
    plot_importance(importance, quality, figures)
    plot_convergence(frame, figures)
    joint = plot_joint(frame, figures)
    for name, table in (("all_validation_trials", frame), ("validation_selected_winners", selected),
                        ("marginal_associations", estimates), ("permutation_associations", importance),
                        ("permutation_folds", importance_folds), ("surrogate_quality", quality),
                        ("joint_associations", joint)):
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    search_summary = []
    findings = []
    for dataset in DATASETS:
        if not (frame.dataset == dataset).any():
            continue
        data = selected[selected.dataset == dataset]
        if not data.empty:
            search_summary.append({"dataset": dataset, "selected_splits": len(data),
                                   "mean_validation_percent": float(data.val_accuracy_percent.mean()),
                                   "mean_test_percent": float(data.test_accuracy_percent.mean()),
                                   "sample_sd_test_percent": float(data.test_accuracy_percent.std(ddof=1))})
        ranges = estimates[estimates.dataset == dataset].groupby("parameter").mean_delta_pp.agg(lambda a: float(a.max() - a.min()))
        predictive = importance[importance.dataset == dataset].sort_values("mean_delta_mae_pp", ascending=False)
        findings.append({"dataset": dataset, "marginal_spread_pp": ranges.to_dict(),
                         "top_predictive_associations": predictive.head(5).to_dict("records"),
                         "surrogate_model_mae_pp": float(quality[quality.dataset == dataset].model_mae_pp.mean()),
                         "zero_baseline_mae_pp": float(quality[quality.dataset == dataset].zero_baseline_mae_pp.mean())})
    write_json(args.output / "summary.json", {"inventory": inventory, "selected_results": search_summary, "findings": findings})
    write_json(args.output / "analysis_manifest.json", {
        "analysis": "exploratory associations from validation-only random-search trials",
        "test_used_in_sensitivity": False, "controlled_one_factor_sweep": False,
        "trials": len(frame), "parameters": list(FIELDS), "spectral_parameters": list(SPECTRAL),
        "marginal_estimator": "within-split centered accuracy; equal weight per split for each parameter level",
        "uncertainty": "95% t intervals over split-level marginal means; not causal effects",
        "surrogate": "one-hot random forest, 128 trees, min_samples_leaf=4, max_features=0.8",
        "surrogate_cv": "leave one split out; entire one-hot group permuted jointly within the held-out split",
        "importance_metric": "permutation increase in validation prediction MAE, in percentage points; negative values retained",
        "permutation_repeats": args.permutation_repeats, "seed": args.seed,
        "inactive_parameter": "dim has no effective architectural role when num_freq is explicitly set in this implementation",
        "source_sha256": digest(Path(__file__)), "input_manifests": manifests,
        "input_log_sha256": {str(p.relative_to(args.input)): digest(p)
                             for p in sorted(args.input.glob("*/split_*/search_trials.jsonl"))}})
    lines = ["# Optuna 搜索记录敏感性分析", "", "本报告使用全部 trial 的验证分数，测试分数不参与参数关联估计。",
             "随机搜索同时改变多个参数，因此图中的趋势是探索性关联，不是控制其他参数后测得的因果效应。", "",
             "## 搜索完成情况", "", "| 数据集 | Trial 数 | 获选划分数 | 状态 |", "|---|---:|---:|---|"]
    for row in inventory:
        lines.append(f"| {row['dataset'].title()} | {row['trials']} | {row['selected_splits']} | {row['status']} |")
    lines += ["", "## 验证选参后每个划分的测试结果", "", "这些是逐 split 独立搜索的结果，不是一个固定配置重跑十次，也不包含按测试分数选出的 top-3 结果。", "",
              "| 数据集 | 验证均值 (%) | 测试均值 ± 样本 SD (%) |", "|---|---:|---:|"]
    for row in search_summary:
        lines.append(f"| {row['dataset'].title()} | {row['mean_validation_percent']:.2f} | {row['mean_test_percent']:.2f} ± {row['sample_sd_test_percent']:.2f} |")
    lines += ["", "## 参数关联", "", "边际跨度是各参数取值的 split 平均中心化验证分数的最大值减最小值；不代表已隔离的单变量效应。", ""]
    for item in findings:
        ranked = sorted(((p, r) for p, r in item["marginal_spread_pp"].items() if p in SPECTRAL), key=lambda a: -a[1])
        names = "、".join(f"{p}（{spread:.2f} pp）" for p, spread in ranked[:3])
        predictive = "、".join(r["parameter"] for r in item["top_predictive_associations"][:3])
        lines.append(f"- {item['dataset'].title()}：谱参数中边际跨度较大的是 {names}。预测置换关联较大的参数为 {predictive}；代理模型 MAE={item['surrogate_model_mae_pp']:.2f} pp，零预测基线 MAE={item['zero_baseline_mae_pp']:.2f} pp。")
    lines += ["", "## 图表与限制", "",
              "- figures/spectral_associations_overview：五个谱参数的六数据集趋势概览。",
              "- figures/spectral_associations_<dataset>：每个数据集的五个谱参数，含 split 层面的 95% t 区间。",
              "- figures/predictive_association_heatmap：留一划分交叉验证的分组置换预测关联；不解释成因果贡献比例。",
              "- figures/validation_search_progress：候选数量与当前最佳验证分数；阴影为十个划分的样本 SD。",
              "- figures/joint_k_num_freq 和 joint_num_layers_num_freq：二参数分组关联，附实际 trial 数，不补造缺失网格。",
              "- 所有图均提供 PNG、PDF 和 SVG。CSV 保存所有曲线、分组计数及重要性折次，便于复核。",
              "- dim 在显式提供 num_freq 时不改变谱字典宽度或网络架构；其统计关联反映搜索噪声或共同变化，不应当作有效谱宽度效应。",
              "- 置信区间不包括所有参数、取值和数据集之间的多重比较校正；不据此挑选显著机制。",
              "- 若代理模型 MAE 不低于零预测基线，其重要性解释尤其有限。",
              "- 历史与补跑任务使用相同源码和准确率协议；补跑任务共享 GPU，因此 train_seconds 不适合直接进行硬件效率比较。",
              "- 随机搜索记录本身不提供固定其他参数的严格敏感性结论；论文图注应注明 exploratory analysis of random-search validation scores。"]
    (args.output / "分析报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed analysis: {args.output}", flush=True)


if __name__ == "__main__":
    main()
