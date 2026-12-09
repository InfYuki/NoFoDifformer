"""Verify the full paired joint-search archive and publish its results in Markdown."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.report_nofo_optimization import holm, link, paired_stats, read, row, table

FAMILIES = ("original", "modified", "grok")
NAMES = {"original": "原版 NoFo", "modified": "改版 NoFo", "grok": "GrokFormer"}
ARMS = {"original": {"original"}, "modified": {"freq_no_decay", "unit_alpha", "second_off"}, "grok": {"grok"}}
DEV = (201, 202, 203)
CONFIRM = tuple(range(301, 311))
DATASETS = ("texas", "cora", "actor", "photo", "citeseer", "pubmed")
PAIRS = (("modified", "original"), ("modified", "grok"), ("original", "grok"))


def require(condition, context):
    if not condition:
        raise ValueError(str(context))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_row(directory, arm, config, seed, stage, splits):
    path = directory / "result.json"
    record = read(path)
    require((record["arm"], record["config"], record["seed"]) == (arm, config, seed), path)
    hashes = tuple(record["split_hashes"])
    require(len(hashes) == 3 and all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in hashes), path)
    require(splits.setdefault(seed, hashes) == hashes, "Unpaired split: %s" % path)
    require(math.isfinite(record["val_loss"]) and record["val_loss"] >= 0 and
            0 <= record["val_accuracy"] <= 1 and
            1 <= record["epoch"] <= record["epochs"] <= config["epoch"], path)
    if stage == "confirm":
        require(0 <= record["test_accuracy"] <= 1, path)
    else:
        require("test_accuracy" not in record, "Development result contains test accuracy: %s" % path)
    return record, path


def verify_family(directory, family, budget, splits):
    protocol = read(directory / "protocol.json")
    require(tuple(protocol["dev_seeds"]) == DEV and tuple(protocol["confirm_seeds"]) == CONFIRM
            and protocol["trials"] == budget and protocol["dataset"] == directory.parent.name
            and protocol["family"] == family, directory / "protocol.json")
    trials = []
    winners = []
    for number in range(budget):
        trial_dir = directory / "trials" / ("%03d" % number)
        summary = read(trial_dir / "summary.json")
        arm, cfg = summary["arm"], summary["config"]
        require(summary["trial"] == number and tuple(summary["dev_seeds"]) == DEV and arm in ARMS[family],
                trial_dir)
        require("test_accuracy" not in summary and set(cfg) == set(protocol["anchor_config"]), trial_dir)
        for name, value in dict(cfg, arm=arm).items():
            if name in protocol["search_space"]:
                require(value in protocol["search_space"][name], trial_dir)
            elif name != "arm":
                require(value == protocol["anchor_config"][name], trial_dir)
        if number == 0:
            require(cfg == protocol["anchor_config"] and arm == protocol["anchor_arm"], trial_dir)
        runs = [verify_row(trial_dir / str(seed), arm, cfg, seed, "dev", splits)[0] for seed in DEV]
        for key in ("val_accuracy", "val_loss"):
            require(math.isclose(mean(r[key] for r in runs), summary[key], rel_tol=1e-12, abs_tol=1e-12),
                    "Development mean mismatch: %s / %s" % (trial_dir, key))
        trials.append(summary)
        winners.append((summary["val_accuracy"], -summary["val_loss"], -number))
    actual = {p.parent.name for p in (directory / "trials").glob("*/summary.json")}
    require(actual == {"%03d" % n for n in range(budget)}, "Trial budget mismatch: %s" % directory)
    frozen = read(directory / "frozen.json")
    require(frozen["protocol_sha256"] == digest(directory / "protocol.json"), directory / "frozen.json")
    selected = trials[max(range(budget), key=winners.__getitem__)]
    require(all(frozen.get(k) == selected[k] for k in ("arm", "config", "trial", "val_accuracy", "val_loss"))
            and tuple(frozen["confirm_seeds"]) == CONFIRM, "Frozen selection mismatch: %s" % directory)
    confirm = [verify_row(directory / "confirm" / str(seed), frozen["arm"], frozen["config"], seed,
                          "confirm", splits) for seed in CONFIRM]
    return dict(directory=directory, protocol=protocol, trials=trials, frozen=frozen, confirm=confirm)


def rank_names(values):
    ordered = sorted(FAMILIES, key=values.get, reverse=True)
    groups = []
    for key in ordered:
        if groups and values[groups[-1][0]] == values[key]:
            groups[-1].append(key)
        else:
            groups.append([key])
    return " > ".join(" = ".join(NAMES[k] for k in group) for group in groups)


def build(root, report, datasets, budget):
    datasets = tuple(datasets)
    require(len(set(datasets)) == len(datasets) and datasets and budget > 0, "Invalid datasets or budget")
    archive, scores, statistics = {}, {}, {}
    locks = {ds + "/" + family: digest(root / ds / family / "frozen.json")
             for ds in DATASETS for family in FAMILIES}
    for ds in datasets:
        splits = {}
        for family in FAMILIES:
            group = verify_family(root / ds / family, family, budget, splits)
            require(read(group["directory"] / "global_freeze.json") == locks, group["directory"])
            archive[ds, family] = group
            scores[ds, family] = [r["test_accuracy"] * 100 for r, _ in group["confirm"]]
        for a, b in PAIRS:
            statistics[ds, a, b] = paired_stats([x - y for x, y in zip(scores[ds, a], scores[ds, b])])
    adjusted = {}
    for a, b in PAIRS:
        adjusted.update(holm({(ds, a, b): statistics[ds, a, b][3] for ds in datasets}))
    improved = [ds for ds in datasets if statistics[ds, "modified", "original"][0] > 0]
    significant = [ds for ds in improved if adjusted[ds, "modified", "original"] < .05]
    lines = ["# NoFo 与 GrokFormer 等预算联合调参", "",
             "相同开发预算下，改版 NoFo 在 %d/%d 张图上取得高于原版的平均测试准确率。"
             "其中经 Holm 校正仍显著提高的有 %d 张（%s）。" %
             (len(improved), len(datasets), len(significant), "、".join(significant) or "无"), "",
             "## 确认集排名与测试准确率", "",
             "表中为种子 301–310 的平均值 ± 样本标准差（%）。排名使用未舍入均值；各图独立选点。"]
    table(lines, ["数据集", *(NAMES[f] for f in FAMILIES), "按均值排名"])
    for ds in datasets:
        averages = {f: mean(scores[ds, f]) for f in FAMILIES}
        row(lines, ds, *("%.2f ± %.2f" % (averages[f], stdev(scores[ds, f])) for f in FAMILIES),
            rank_names(averages))
    lines.extend(["", "## 确认集配对差值", "",
                  "逐图计算同种子测试准确率差（百分点）。区间为逐项双侧 95%% 配对 t 区间，p 值按每对模型跨 %d 张图分别作 Holm 校正。"
                  "同一图的随机划分可能共享节点。" % len(datasets)])
    table(lines, ["数据集", "比较", "平均差（百分点）", "95% 区间", "双侧 p", "Holm p"])
    for (ds, a, b), (avg, lo, hi, p) in statistics.items():
        row(lines, ds, NAMES[a] + " − " + NAMES[b], "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi),
            "%.5g" % p, "%.5g" % adjusted[ds, a, b])
    lines.extend(["", "## 搜索与核验", "",
                  "每图每组评估 %d 个候选，每个候选在开发种子 201、202、203 上训练。选取平均验证准确率最高者，"
                  "平局时依次选择平均验证交叉熵更低、候选编号更小者。三组各冻结一套完整配置，分别在十个新种子上确认。"
                  "共核验 %d 次开发和 %d 次确认训练的结果文件，并逐种子比较三组的训练、验证、测试索引哈希。" %
                  (budget, len(datasets) * 3 * budget * len(DEV), len(datasets) * 3 * len(CONFIRM))])
    for ds in datasets:
        lines.extend(["", "## " + ds, "", "### 搜索空间与起始配置", ""])
        table(lines, ["模型组", "优化器与采样器", "搜索边界或离散选项", "起始变体与参数"])
        for family in FAMILIES:
            group = archive[ds, family]
            protocol = group["protocol"]
            desc = lambda value: "`" + json.dumps(value, ensure_ascii=False, sort_keys=True) + "`"
            row(lines, link(NAMES[family], group["directory"] / "protocol.json", report),
                desc(protocol["optimizer"]) + " / " + desc(protocol["sampler"]),
                desc(protocol["search_space"]), desc(protocol["anchor_arm"]) + " " + desc(protocol["anchor_config"]))
        lines.extend(["", "### 入选参数", ""])
        table(lines, ["模型组", "变体", "候选", "开发准确率 %", "开发交叉熵", "训练参数量", "完整训练配置"])
        for family in FAMILIES:
            group = archive[ds, family]
            spec = group["frozen"]
            count = {r["parameters"] for r, _ in group["confirm"]}
            require(len(count) == 1, "Parameter counts differ for %s/%s" % (ds, family))
            row(lines, NAMES[family], spec["arm"], link(str(spec["trial"]), group["directory"] / "frozen.json", report),
                "%.3f" % (100 * spec["val_accuracy"]), "%.5f" % spec["val_loss"], count.pop(),
                "`" + json.dumps(spec["config"], ensure_ascii=False, sort_keys=True) + "`")
        lines.extend(["", "### 开发候选与逐划分记录", "",
                      "三列验证准确率对应开发种子 201、202、203，单位为 %。点击数值可查看该次配置、轮次及划分哈希。"])
        table(lines, ["模型组", "候选", "变体", "201", "202", "203", "平均验证准确率 %", "平均验证交叉熵"])
        for family in FAMILIES:
            group = archive[ds, family]
            for s in group["trials"]:
                trial = group["directory"] / "trials" / ("%03d" % s["trial"])
                paths = [trial / str(seed) / "result.json" for seed in DEV]
                row(lines, NAMES[family], link(str(s["trial"]), trial / "summary.json", report), s["arm"],
                    *(link("%.3f" % (100 * read(p)["val_accuracy"]), p, report) for p in paths),
                    "%.3f" % (100 * s["val_accuracy"]), "%.5f" % s["val_loss"])
        lines.extend(["", "### 逐划分确认结果", ""])
        table(lines, ["种子", *(NAMES[f] + " 测试 %" for f in FAMILIES), "改版 − 原版（百分点）"])
        for i, seed in enumerate(CONFIRM):
            row(lines, seed, *(link("%.3f" % scores[ds, f][i], archive[ds, f]["confirm"][i][1], report)
                              for f in FAMILIES),
                "%+.3f" % (scores[ds, "modified"][i] - scores[ds, "original"][i]))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("runs/nofo_joint_optuna"))
    p.add_argument("--output", type=Path)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--trials", type=int, default=24)
    args = p.parse_args()
    build(args.input, args.output or args.input / "report.md", args.datasets, args.trials)

