"""Generate the Chinese report for paired NoFo optimization experiments."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import t


LABEL = {"original": "原版", "grok": "GrokFormer", "second_off": "关闭差分第二项",
         "freq_no_decay": "频率增量免衰减", "unit_alpha": "单位范数 α 初始化"}
PAIRS = ((1, 0), (1, 2), (0, 2))
CONFIRM = tuple(range(101, 111))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def link(title, path, report):
    relative = Path(os.path.relpath(path, report.parent)).as_posix()
    return f"[{title}](<{relative}>)"


def load(folder):
    frozen = read(folder / "frozen.json")
    selected = frozen["selected"]
    if [s["arm"] for s in selected][::2] != ["original", "grok"] or len(selected) != 3:
        raise ValueError(f"Unexpected frozen arm order in {folder}")
    rows = []
    for seed in CONFIRM:
        paired = []
        for spec in selected:
            path = folder / "confirm" / str(seed) / (
                f"{spec['arm']}_lr{spec['scale']:g}") / "result.json"
            r = read(path)
            if (r["seed"], r["arm"], r["lr_scale"], r["config"]) != (
                    seed, spec["arm"], spec["scale"], spec["config"]):
                raise ValueError(f"Frozen settings mismatch at {path}")
            if not 0 <= r["test_accuracy"] <= 1:
                raise ValueError(f"Invalid test accuracy at {path}")
            paired.append((r, path))
        if len({tuple(r["split_hashes"]) for r, _ in paired}) != 1:
            raise ValueError(f"Unpaired splits in {folder}, seed {seed}")
        rows.append(paired)
    return frozen, rows


def paired_stats(differences):
    avg = mean(differences)
    se = stdev(differences) / math.sqrt(len(differences))
    df = len(differences) - 1
    width = t.ppf(.975, df) * se
    p = 2 * t.sf(abs(avg) / se, df) if se else float(avg == 0)
    return avg, avg - width, avg + width, p


def holm(pvalues):
    order = sorted(pvalues, key=pvalues.get)
    adjusted = {}
    highest = 0
    for pos, key in enumerate(order):
        highest = max(highest, min(1, (len(order) - pos) * pvalues[key]))
        adjusted[key] = highest
    return adjusted


def table(lines, headers):
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])


def row(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def build(root, report, datasets):
    loaded = {ds: load(root / ds) for ds in datasets}
    stats = {}
    for ds, (_, rows) in loaded.items():
        for a, b in PAIRS:
            stats[ds, a, b] = paired_stats([
                100 * (pair[a][0]["test_accuracy"] - pair[b][0]["test_accuracy"])
                for pair in rows])
    adjusted = {}
    for a, b in PAIRS:
        adjusted.update(holm({(ds, a, b): stats[ds, a, b][3] for ds in datasets}))
    positive = [ds for ds in datasets if stats[ds, 1, 0][0] > 0]
    gains = [ds for ds in positive if adjusted[ds, 1, 0] < .05]
    drops = [ds for ds in datasets if stats[ds, 1, 0][0] < 0 and adjusted[ds, 1, 0] < .05]
    lines = ["# NoFo 优化实验", "",
             f"确认集上，改版在 {len(positive)}/{len(datasets)} 个数据集的平均测试准确率高于原版。"
             f"经 Holm 校正，显著提高的数据集为{'、'.join(gains) or '零个'}，"
             f"显著降低的数据集为{'、'.join(drops) or '零个'}。", "",
             "## 确认集测试准确率", "",
             "每个数据集使用种子 101–110，三种模型共享每个种子的训练、验证及测试划分。表中为十次测试准确率的均值与样本标准差，单位为 %。"]
    table(lines, ["数据集", "选定改动", "原版", "改版", "GrokFormer"])
    for ds, (fr, rows) in loaded.items():
        samples = [[100 * pair[i][0]["test_accuracy"] for pair in rows] for i in range(3)]
        row(lines, ds, LABEL[fr["selected"][1]["arm"]],
            *(f"{mean(s):.2f} ± {stdev(s):.2f}" for s in samples))
    lines.extend(["", "## 配对差值与不确定性", "",
                  f"按种子计算测试准确率差值（百分点），报告双侧配对 t 检验与逐项 95% t 置信区间。"
                  f"按预设协议，每一对模型的 {len(datasets)} 张图构成一个 Holm 校正族，显著性水平 0.05。区间反映随机划分与训练的变化，同一图上的划分可能重叠。"])
    table(lines, ["数据集", "比较", "平均差值", "95% CI", "原始 p", "Holm p"])
    names = ["原版", "改版", "GrokFormer"]
    for (ds, a, b), (avg, lo, hi, p) in stats.items():
        row(lines, ds, f"{names[a]} − {names[b]}", f"{avg:+.2f}",
            f"[{lo:+.2f}, {hi:+.2f}]", f"{p:.4g}", f"{adjusted[ds,a,b]:.4g}")
    for ds, (fr, rows) in loaded.items():
        folder = root / ds
        lines.extend(["", f"## {ds}", "", "### 开发集选择", "",
                      "开发种子为 " + "、".join(map(str, fr["dev_seeds"])) +
                      "。各模型组按平均验证准确率选择配置，同分时取平均验证损失较低者。"
                      + link("冻结配置与开发记录", folder / "frozen.json", report)])
        table(lines, ["开发方案", "学习率倍率", "验证准确率 %", "验证损失", "进入确认"])
        for score in fr["scores"]:
            row(lines, LABEL[score["arm"]], score["scale"], f"{100*score['val_accuracy']:.2f}",
                f"{score['val_loss']:.4f}", "是" if score in fr["selected"] else "")
        lines.extend(["", "### 同学习率的单因素对照", "",
                      "每项改动均与相同学习率、相同划分的原版从头训练配对。准确率与交叉熵取各自验证选中的检查点。漂移取第 25 次参数更新后的频率位移范数。以下均为三个开发种子的平均配对差。"])
        table(lines, ["改动", "学习率倍率", "验证准确率差（百分点）", "验证交叉熵差", "频率漂移差"])
        for score in fr["scores"]:
            arm, scale = score["arm"], score["scale"]
            if arm in ("original", "grok"):
                continue
            changes = []
            for seed in fr["dev_seeds"]:
                split = folder / "dev" / str(seed)
                base, changed = (read(split / f"{name}_lr{scale:g}" / "result.json")
                                 for name in ("original", arm))
                if base["split_hashes"] != changed["split_hashes"] or base["config"] != changed["config"]:
                    raise ValueError(f"Development pair mismatch at {split}")
                changes.append((100 * (changed["val_accuracy"] - base["val_accuracy"]),
                                changed["val_loss"] - base["val_loss"],
                                changed["diagnostics"]["25"]["omega_drift"] - base["diagnostics"]["25"]["omega_drift"]))
            row(lines, LABEL[arm], scale, *(f"{mean(column):+.4f}" for column in zip(*changes)))
        lines.extend(["", "### 选定训练参数", ""])
        for s in fr["selected"]:
            lines.append(f"- {LABEL[s['arm']]}　`{json.dumps(s['config'], sort_keys=True, ensure_ascii=False)}`")
        lines.extend(["", "### 确认训练轨迹", "",
                      "在指定优化步反向传播后、更新前计算指标。每步仅纳入原版和改版均有记录的种子，数值为这些种子的均值。频率漂移是相对初始化的 L2 范数，衰减占优比例统计衰减项绝对值超过损失梯度的频率增量。"])
        table(lines, ["步", "模型", "配对数", "频率漂移", "滤波响应 RMS", "增量梯度范数", "衰减项范数", "衰减占优 %"])
        steps = sorted({int(k) for pair in rows for r, _ in pair[:2] for k in r["diagnostics"]})
        for step in steps:
            matched = [pair for pair in rows if all(str(step) in r["diagnostics"] for r, _ in pair[:2])]
            if not matched:
                continue
            for i in (0, 1):
                records = [pair[i][0]["diagnostics"][str(step)] for pair in matched]
                fields = ("omega_drift", "response_rms", "delta_grad_norm", "delta_decay_norm")
                row(lines, step, names[i], len(records), *(f"{mean(r[k] for r in records):.4g}" for k in fields),
                    f"{100*mean(r['decay_dominant_fraction'] for r in records):.2f}")
        lines.extend(["", "### 逐种子测试明细", "",
                      "点击准确率可查看该次训练的配置、划分哈希、最佳轮次、验证指标与已记录轨迹。"])
        table(lines, ["种子", "原版 %", "改版 %", "GrokFormer %", "改版 − 原版（百分点）"])
        for seed, pair in zip(CONFIRM, rows):
            scores = [100*r["test_accuracy"] for r, _ in pair]
            row(lines, seed, *(link(f"{v:.2f}", p, report) for v, (_, p) in zip(scores, pair)),
                f"{scores[1]-scores[0]:+.2f}")
    lines.extend(["", "## 对排查推测的验证", "",
                  "使用历史选定配置及原学习率，对三个开发划分逐次比较。第二列统计单位范数 α 与原版首步频率分类梯度范数的比值，再取中位数。第三列为仅关闭频率增量权重衰减后，第 25 步相对初值的频率位移范数与原版之差，再取平均。"])
    table(lines, ["数据集", "单位范数 α 的首步梯度倍率", "免衰减的第 25 步位移差"])
    for ds, (fr, _) in loaded.items():
        ratios, shifts = [], []
        for seed in fr["dev_seeds"]:
            split = root / ds / "dev" / str(seed)
            base, unit, no_decay = (read(split / f"{arm}_lr1" / "result.json")["diagnostics"]
                                    for arm in ("original", "unit_alpha", "freq_no_decay"))
            ratios.append(unit["0"]["delta_grad_norm"] / base["0"]["delta_grad_norm"])
            shifts.append(no_decay["25"]["omega_drift"] - base["25"]["omega_drift"])
        row(lines, ds, f"{median(ratios):.1f}×", f"{mean(shifts):+.3f}")
    lines.extend(["", "首步梯度和早期频率位移可以解释优化轨迹。最终分类收益以独立确认表为准。比较差分第二项时，两个模型均从头训练；历史冻结权重上的单次推理干预无法替代这一对照。", "",
                  "## 代码与复现", "",
                  "正式入口可使用 `python -m scripts.train --optimization original`，也可在相同数据集与训练参数下选择 `freq_no_decay`、`unit_alpha` 或 `second_off`。默认 original。复现本文的选点、划分和学习率预算请使用专用训练脚本。", "",
                  "```bash", "PYTHON=python bash scripts/run_nofo_optimization.sh runs/nofo_optimization",
                  "python -m scripts.report_nofo_optimization --input runs/nofo_optimization", "```", "",
                  "六图共 180 次开发训练和 180 次确认训练。开发阶段改版合计有三种结构设置、两档学习率，原版和官方 GrokFormer 分别有两档学习率。每个数据集最终各冻结一套配置。确认阶段每种模型每图训练十次。每一份确认预测均可通过 scripts/verify_nofo_confirmation.py 按数据集回放。"])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/nofo_candidates"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["texas", "cora", "actor", "photo", "citeseer", "pubmed"])
    args = parser.parse_args()
    build(args.input, args.output or args.input / "report.md", args.datasets)
