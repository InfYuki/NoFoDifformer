"""Audit completed paired records and render the replication report."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats


PUBLISHED = {
    "cora": (89.57, 1.43), "citeseer": (81.92, 1.25),
    "pubmed": (91.39, .51), "photo": (95.52, .52),
    "actor": (42.98, 1.48), "texas": (94.59, 2.08),
}


def fmt(values):
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}"


def original_scores(path):
    if not path.exists():
        return []
    text = path.read_text(errors="replace").replace("\r", "\n")
    scores = re.findall(r"(?m)^.*?\b(0\.\d+|1\.0) (0\.\d+|1\.0)\s*$", text)
    values = [100 * float(test) for _, test in scores]
    if len(values) == 10:
        summaries = re.findall(r"(?m)^(0\.\d+|1\.0)\s*$", text)
        if not summaries:
            return values[:9]
        assert abs(100 * float(summaries[-1]) - np.mean(values)) < 1e-6, path
    return values


def audit_record(path, dataset, seed):
    record = json.loads(path.read_text())
    choice = json.loads(path.with_name(path.stem + ".selection.json").read_text())
    assert (record["dataset"], record["seed"]) == (dataset, seed)
    assert record["split_hashes"] == choice["split_hashes"]
    assert len(record["split_hashes"]) == 3
    scores, indices, labels = {}, None, None
    for method in ("grok", "nofo"):
        row = record["methods"][method]
        candidates = row["candidates"]
        assert [c["candidate"] for c in candidates] == list(range(8))
        selected = max(candidates, key=lambda c: (
            c["val_accuracy"], -c["val_loss"], -c["candidate"]))
        assert row["selected"] == selected == choice["methods"][method]["selected"]
        assert "test_accuracy" not in choice["methods"][method]
        assert (path.parent / row["checkpoint"]).is_file()
        with np.load(path.parent / f"{method}_{seed:02d}_predictions.npz") as pred:
            if indices is None:
                indices, labels = pred["indices"], pred["labels"]
            assert np.array_equal(indices, pred["indices"])
            assert np.array_equal(labels, pred["labels"])
            assert len(indices) == record["split_sizes"][2]
            actual_hash = hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
            assert actual_hash == record["split_hashes"][2], (dataset, seed, method, "test indices")
            score = float(np.mean(pred["predictions"] == labels))
            assert abs(score - row["test_accuracy"]) < 1e-6
            scores[method] = 100 * score
    return scores, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    split_audit_path = args.run / "dataset_split_audit.json"
    split_audit = json.loads(split_audit_path.read_text()) if split_audit_path.is_file() else None
    manifest = args.run / "candidate_manifest.json"
    plan = json.loads(manifest.read_text()) if manifest.is_file() else None
    if args.require_complete and (split_audit is None or plan is None):
        raise SystemExit("Missing split audit or candidate manifest")
    lines = [
        "# GrokFormer 复现与 NoFoDifformer 配对比较", "",
        "原文配置来自 [GrokFormer 官方脚本](https://github.com/GGA23/GrokFormer/blob/014944357beaec6ab8dc45951466c56b734588d8/run.sh)。"
        "原报数值来自 [ICML 论文表 2](https://proceedings.mlr.press/v267/ai25d.html)。", "",
        "原文配置版使用同一服务器数据缓存和种子 1–10，沿用官方模型、配置及 200 轮早停。"
        "兼容补丁调整 TorchMetrics 调用，并为不触发早停的运行补上原有选点规则。", "",
        "重新调参版在每个种子对应的划分上为两个模型分别训练 8 个候选。"
        "先按验证准确率选轮次，再按验证准确率、验证损失和候选编号选配置。"
        "训练最多 2,000 轮，验证损失早停耐心值为 200。写入配置选择后评估获选模型的测试集。"
        "各方法均值和样本标准差在十个划分上计算。", "",
        "同一划分中，两个模型共享训练、验证和测试索引，候选训练按同一编号种子重新初始化。"
        "官方配置复跑沿用官方脚本的随机数消耗顺序。调参前后的差值同时包含训练流程的差异，宜作描述性比较。"
        "两模型的配对推断以统一流程的调参组为准。"
        "候选范围来自官方参数、项目历史命令和预设随机抽样，两边候选数相同，搜索空间可因模型而异。"
        "获选参数代表各划分和候选范围内的验证集最优选择。", "",
        "| 数据集 | 原报 % | 原文配置复跑 % | GrokFormer 调参 % | NoFoDifformer 调参 % | 配对差 pp [95% CI] | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    results, tests, detail, total_original, total_pairs = {}, [], [], 0, 0
    baseline_runs, tuned_grok_runs = {}, {}
    for ds, (mean, sd) in PUBLISHED.items():
        orig = original_scores(args.run / "original" / f"{ds}.log")
        assert len(orig) <= 10
        assert all(0 < score <= 100 for score in orig)
        baseline_runs[ds] = orig
        total_original += len(orig)
        paired = []
        for seed in range(1, 11):
            path = args.run / "matched" / ds / f"{seed:02d}.json"
            if path.exists():
                scores, record = audit_record(path, ds, seed)
                if split_audit is not None:
                    expected = split_audit[ds]["splits"][str(seed)]
                    assert record["split_hashes"] == expected["hashes"], (ds, seed, "split hashes")
                    assert record["split_sizes"] == expected["sizes"], (ds, seed, "split sizes")
                if plan is not None:
                    for method in ("grok", "nofo"):
                        actual = [c["config"] for c in record["methods"][method]["candidates"]]
                        assert actual == plan[ds][method], (ds, seed, method, "candidate manifest")
                paired.append((scores, record))
        total_pairs += len(paired)
        g = [scores["grok"] for scores, _ in paired]
        n = [scores["nofo"] for scores, _ in paired]
        if len(paired) == 10:
            tuned_grok_runs[ds] = g
            delta = np.array(n) - g
            avg = float(np.mean(delta))
            se = float(stats.sem(delta))
            radius = float(stats.t.ppf(.975, 9) * se)
            p = float(stats.ttest_1samp(delta, 0).pvalue) if se else float(avg == 0)
            tests.append((p, ds))
            results[ds] = (fmt(g), fmt(n), f"{avg:+.2f} [{avg-radius:+.2f}, {avg+radius:+.2f}]")
        for scores, row in paired:
            seed = row["seed"]
            configs = [row["methods"][m]["selected"] for m in ("grok", "nofo")]
            detail.append((ds, seed, scores, configs, row["split_sizes"]))
        results.setdefault(ds, (f"{len(g)}/10", f"{len(n)}/10", "—"))
        results[ds] = (f"{mean:.2f} ± {sd:.2f}", fmt(orig) if len(orig) == 10 else f"{len(orig)}/10", *results[ds])
    complete = total_original == total_pairs == 60
    if args.require_complete and not complete:
        raise SystemExit(f"Incomplete: {total_original} originals, {total_pairs} pairs")
    adjusted, previous = {}, 0.
    if len(tests) == 6:
        for rank, (raw, ds) in enumerate(sorted(tests)):
            previous = max(previous, min(1., raw * (6 - rank)))
            adjusted[ds] = f"{previous:.4g}"
    for ds, values in results.items():
        lines.append("| " + " | ".join((ds, *values, adjusted.get(ds, "—"))) + " |")
    if complete:
        effects = {}
        for ds, _, scores, _, _ in detail:
            effects.setdefault(ds, []).append(scores["nofo"] - scores["grok"])
        higher = [ds for ds, values in effects.items() if np.mean(values) > 0]
        lower = [ds for ds, values in effects.items() if np.mean(values) < 0]
        significant = [ds for ds, p in adjusted.items() if float(p) < .05]
        lines += ["", "## 给审稿人的结果解读", "",
                  f"NoFoDifformer 的配对均值更高的数据集为 {', '.join(higher) or '无'}，"
                  f"GrokFormer 的配对均值更高的数据集为 {', '.join(lower) or '无'}。"
                  f"Holm 校正后达到 0.05 水平的数据集为 {', '.join(significant) or '无'}。"
                  "这些结果应按数据集报告，并与原论文公开数值区分。", "",
                  "两模型使用相同数据缓存、划分、硬件和训练规则，并各享有 8 次验证选参机会。"
                  "不同种子的划分可能重叠，因此区间和检验是对这些重复划分的近似统计描述。"]
    lines += ["", f"状态：原文配置 {total_original}/60，配对调参 {total_pairs}/60。", "",
              "配对差为 NoFoDifformer 减 GrokFormer。各图的 95% t 区间未作多重校正，双侧 p 值按六图 Holm 校正。", "",
              ]
    if split_audit:
        lines += ["## 实际输入与划分", "",
                  "预先设置训练种子后，官方与本地划分函数在 60 个划分上的节点索引及顺序一致。"
                  "划分采用训练类别配额，实际节点数以缓存为准。", "",
                  "| 数据集 | 节点 | 特征 | 类别 | 保留谱秩 | 训练 / 验证 / 测试 |",
                  "|---|---:|---:|---:|---:|---|"]
        for ds, row in split_audit.items():
            sizes = " / ".join(str(n) for n in row["splits"]["1"]["sizes"])
            lines.append(f'| {ds} | {row["nodes"]} | {row["features"]} | {row["classes"]} | {row["retained_eigenvalues"]} | {sizes} |')
    if tuned_grok_runs:
        lines += ["", "## GrokFormer 调参相对原文配置", "",
                  "以下按同一数据缓存和划分种子对照。原文配置保留官方脚本的训练流程，调参行采用统一的选参流程。"
                  "正差表示这次验证选参后测试均值更高。", "",
                  "| 数据集 | 原文配置 % | 验证选参 % | 均值差 pp |",
                  "|---|---:|---:|---:|"]
        for ds, tuned in tuned_grok_runs.items():
            baseline = baseline_runs[ds]
            if len(baseline) == 10:
                lines.append(f"| {ds} | {fmt(baseline)} | {fmt(tuned)} | {np.mean(tuned)-np.mean(baseline):+.2f} |")
    lines += ["", "## 原文配置逐次测试准确率", "",
              "| 数据集 | " + " | ".join(str(i) for i in range(1, 11)) + " |",
              "|---|" + "---:|" * 10]
    for ds, scores in baseline_runs.items():
        values = [f"{v:.4f}" for v in scores] + ["—"] * (10 - len(scores))
        lines.append("| " + " | ".join((ds, *values)) + " |")
    if plan is not None:
        lines.extend(["", "## 原文配置参数", "",
                      "全部数据集使用 Adam、学习率 0.01、隐藏维度 128、最多 2,000 轮和验证损失早停 200 轮。", "",
                      "| 数据集 | 层数 | 谱阶 | 头数 | dim | tran / feat / prop dropout | 权重衰减 |",
                      "|---|---:|---:|---:|---:|---|---:|"])
        for ds in PUBLISHED:
            cfg = plan[ds]["original"]
            drop = " / ".join(str(cfg[k]) for k in ("tran_dropout", "feat_dropout", "prop_dropout"))
            lines.append(f'| {ds} | {cfg["nlayer"]} | {cfg["k"]} | {cfg["nheads"]} | {cfg["dim"]} | {drop} | {cfg["weight_decay"]:g} |')
    lines += ["",
              "## 逐划分结果和获选配置", "",
              "| 数据集 | 种子 | 划分大小 | GrokFormer % | NoFoDifformer % | GrokFormer 候选 / epoch | NoFoDifformer 候选 / epoch |",
              "|---|---:|---|---:|---:|---|---|"]
    for ds, seed, scores, configs, sizes in detail:
        a, b = [f'{c["candidate"]} / {c["epoch"]}' for c in configs]
        lines.append(f'| {ds} | {seed} | {sizes} | {scores["grok"]:.4f} | {scores["nofo"]:.4f} | {a} | {b} |')
    if detail:
        lines += ["", "## 调参获选参数", "",
                  "以下配置按数据集、模型和候选编号合并，括号内为采用该配置的划分种子。", ""]
        selections = {}
        for ds, seed, _, configs, _ in detail:
            for method, config in zip(("GrokFormer", "NoFoDifformer"), configs):
                key = (ds, method, config["candidate"])
                if key not in selections:
                    selections[key] = (config["config"], [])
                selections[key][1].append(seed)
        for (ds, method, candidate), (cfg, seeds) in selections.items():
            options = " ".join(f"--{k} {v}" for k, v in sorted(cfg.items()))
            lines.append(f"- {ds} · {method} · 候选 {candidate}（种子 {', '.join(map(str, seeds))}） `{options}`")
    lines += ["", "候选参数和选点记录见 `matched/<dataset>/<seed>.json`。"
              "原文配置逐次成绩见 `original/<dataset>.log`。"
              "上游提交、补丁、环境和数据校验值见运行目录内的同名清单。"]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified originals={total_original}, matched={total_pairs}")


if __name__ == "__main__":
    main()
