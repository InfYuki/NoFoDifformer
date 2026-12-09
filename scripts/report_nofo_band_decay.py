"""Audit the six-graph frequency-decay confirmation and write its paired report."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from scripts.report_nofo_fixed import DATASETS, read, require
from scripts.report_nofo_joint import verify_row
from scripts.report_nofo_optimization import holm, paired_stats, row, table


SEEDS = tuple(range(9201, 9211))
CANDIDATE = "band_no_decay"
REFERENCES = ("band_residual", "grok")
ARMS = ("band_residual", CANDIDATE, "grok")
NAMES = {
    "band_residual": "原频带残差 NoFo",
    CANDIDATE: "频率增量免衰减 NoFo",
    "grok": "固定 GrokFormer",
}


def audited_scores(root):
    protocol_path = root / "protocol.json"
    protocol = read(protocol_path)
    require(tuple(protocol["seeds"]) == SEEDS and set(protocol["datasets"]) == set(DATASETS),
            protocol_path)
    expected_paths = {root / ds / arm / str(seed) / "result.json"
                      for ds in DATASETS for arm in ARMS for seed in SEEDS}
    actual_paths = set(root.glob("*/*/*/result.json"))
    if actual_paths != expected_paths:
        missing, extra = sorted(expected_paths - actual_paths), sorted(actual_paths - expected_paths)
        raise ValueError(f"Run inventory mismatch: {len(missing)} missing, {len(extra)} unexpected. "
                         f"First affected path: {(missing or extra)[0]}")

    scores = {}
    for ds in DATASETS:
        configs = protocol["datasets"][ds]
        splits, parameter_counts = {}, {}
        for arm in ARMS:
            config = configs["grok" if arm == "grok" else "nofo"]
            group = []
            counts = set()
            for seed in SEEDS:
                run, path = verify_row(root / ds / arm / str(seed), arm, config, seed, "confirm", splits)
                require(type(run["parameters"]) is int and run["parameters"] > 0, path)
                require(all(type(run[key]) in (int, float)
                            for key in ("test_accuracy", "val_accuracy", "val_loss")), path)
                counts.add(run["parameters"])
                group.append(run["test_accuracy"])
            require(len(counts) == 1, root / ds / arm)
            parameter_counts[arm] = counts.pop()
            scores[ds, arm] = group
        require(parameter_counts[CANDIDATE] == parameter_counts["band_residual"], root / ds)
        require(len({hashes[2] for hashes in splits.values()}) == len(SEEDS), root / ds)
    return scores


def render(root):
    scores = audited_scores(root)
    lines = [
        "# 频带残差 NoFo 的频率增量免衰减实验", "",
        "六张图各使用十个确认划分（种子 9201–9210），每个划分运行三个模型，共核对 180 份记录。"
        "两组 NoFo 共享逐图冻结的模型配置及参数量，比较频率增量的 Adam 权重衰减设置。"
        "三组在同一数据集和种子下共享训练、验证及测试节点。配置见[冻结协议](protocol.json)。",
        "", "## 测试准确率", "",
        "每格为十个测试划分的均值 ± 样本标准差，单位为 %。",
    ]
    table(lines, ["数据集", *(NAMES[arm] for arm in ARMS)])
    for ds in DATASETS:
        row(lines, ds, *(f"{100 * mean(scores[ds, arm]):.3f} ± {100 * stdev(scores[ds, arm]):.3f}"
                         for arm in ARMS))

    lines.extend(["", "## 配对差异", "",
                  "差值为免衰减 NoFo 减去对照的测试准确率，单位为百分点。"
                  "区间为逐图双侧 95% 配对 t 区间。每种对照分别在六张图内作 Holm 校正。"])
    for reference in REFERENCES:
        stats = {ds: paired_stats([100 * (a - b) for a, b in zip(scores[ds, CANDIDATE],
                                                                 scores[ds, reference])])
                 for ds in DATASETS}
        adjusted = holm({ds: values[3] for ds, values in stats.items()})
        wins = sum(values[0] > 1e-12 for values in stats.values())
        ties = sum(abs(values[0]) <= 1e-12 for values in stats.values())
        significant = sum(values[0] > 0 and adjusted[ds] < .05 for ds, values in stats.items())
        lines.extend(["", f"### 与{NAMES[reference]}比较", "",
                      f"免衰减 NoFo 均值领先 {wins} 图、持平 {ties} 图、落后 {len(DATASETS)-wins-ties} 图。"
                      f"其中 {significant} 图的正向差异通过 Holm 校正（α=0.05）。"])
        table(lines, ["数据集", "配对均差", "95% 区间", "双侧 p", "Holm p"])
        for ds, (delta, lo, hi, p_value) in stats.items():
            row(lines, ds, f"{delta:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{p_value:.5g}",
                f"{adjusted[ds]:.5g}")

    lines.extend(["", "## 划分与解释范围", "",
                  "本轮沿用历史训练类别配额。样本较少的类别可能全部进入训练集，"
                  "因此测试准确率反映剩余测试节点的类别分布。"
                  "不同种子在同一张图上重复抽样，节点可能重叠。"
                  "配对区间描述这些划分及初始化的波动。"])
    count_files = {ds: root / ds / "class_counts.json" for ds in DATASETS}
    if any(path.is_file() for path in count_files.values()):
        table(lines, ["数据集", "每划分测试节点", "测试覆盖类别数（最小–最大）", "十次测试均缺失的类别编号"])
        for ds, path in count_files.items():
            counts = read(path)
            require(set(counts) == set(map(str, SEEDS)), path)
            test = [counts[str(seed)]["test"] for seed in SEEDS]
            require(all(len(c) == len(test[0]) and c and all(type(n) is int and n >= 0 for n in c)
                        for c in test), path)
            sizes = {sum(c) for c in test}
            require(len(sizes) == 1 and min(sizes) > 0, path)
            present = [sum(n > 0 for n in c) for c in test]
            absent = [str(i) for i, values in enumerate(zip(*test)) if not any(values)]
            row(lines, ds, sizes.pop(), f"{min(present)}–{max(present)} / {len(test[0])}",
                "、".join(absent) or "无")
    lines.extend(["", "## 逐种子测试准确率（%）"])
    table(lines, ["数据集", "种子", *(NAMES[arm] for arm in ARMS)])
    for ds in DATASETS:
        for i, seed in enumerate(SEEDS):
            row(lines, ds, seed, *(f"[{100 * scores[ds, arm][i]:.4f}]({ds}/{arm}/{seed}/result.json)"
                                   for arm in ARMS))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing protocol.json and run records")
    args = parser.parse_args()
    report = render(args.results)
    path = args.results / "report.md"
    path.write_text(report, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
