"""Verify and summarize the fixed NoFo six-graph confirmation experiment."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t


DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
FAMILIES = ("freq_no_decay", "grok")
DEV = list(range(6101, 6104))
CONFIRM = list(range(6201, 6211))
TRIALS = 24


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, path):
    if not condition:
        raise ValueError(f"Invalid or inconsistent experiment record at {path}")


def load_run(folder, seed, arm, config, splits, confirmation):
    path = folder / str(seed) / "result.json"
    record = read(path)
    hashes = record["split_hashes"]
    require(len(hashes) == 3 and all(len(h) == 64 for h in hashes), path)
    require(hashes == splits.setdefault(seed, hashes), path)
    require(record["seed"] == seed and record["arm"] == arm and record["config"] == config, path)
    require(("test_accuracy" in record) == confirmation, path)
    require(0 <= record["val_accuracy"] <= 1 and math.isfinite(record["val_loss"]), path)
    if confirmation:
        require(0 <= record["test_accuracy"] <= 1, path)
    return record


def verify_group(root, dataset, arm, manifest, splits):
    folder = root / dataset / arm
    protocol_path = folder / "protocol.json"
    protocol = read(protocol_path)
    freeze_path = folder / "frozen.json"
    frozen = read(freeze_path)
    require(manifest[f"{dataset}/{arm}"] == digest(freeze_path), freeze_path)
    require(frozen["protocol_sha256"] == digest(protocol_path), protocol_path)
    require(protocol["dataset"] == dataset and protocol["family"] == arm
            and protocol["anchor_arm"] == arm and protocol["trials"] == TRIALS
            and protocol["dev_seeds"] == DEV and protocol["confirm_seeds"] == CONFIRM,
            protocol_path)
    space = protocol["search_space"]
    anchor = protocol["anchor_config"]
    require("arm" not in space and "arm" not in anchor, protocol_path)
    summaries = []
    for trial in range(TRIALS):
        trial_folder = folder / "trials" / f"{trial:03d}"
        summary_path = trial_folder / "summary.json"
        summary = read(summary_path)
        config = summary["config"]
        require(summary["trial"] == trial and summary["arm"] == arm
                and summary["dev_seeds"] == DEV and "test_accuracy" not in summary,
                summary_path)
        require(all(config[key] in choices for key, choices in space.items())
                and config == dict(anchor, **{key: config[key] for key in space}), summary_path)
        rows = [load_run(trial_folder, seed, arm, config, splits, False) for seed in DEV]
        for metric in ("val_accuracy", "val_loss"):
            mean = statistics.mean(row[metric] for row in rows)
            require(math.isclose(summary[metric], mean, rel_tol=1e-12, abs_tol=1e-12), summary_path)
        summaries.append(summary)
    best = max(summaries, key=lambda row: (row["val_accuracy"], -row["val_loss"], -row["trial"]))
    require(frozen == dict(best, confirm_seeds=CONFIRM, protocol_sha256=digest(protocol_path)),
            freeze_path)
    return protocol, frozen, [
        load_run(folder / "confirm", seed, arm, frozen["config"], splits, True)
        for seed in CONFIRM
    ]


def render(root):
    manifest_path = root / "global_freeze.json"
    manifest = read(manifest_path)
    require(set(manifest) == {f"{ds}/{arm}" for ds in DATASETS for arm in FAMILIES}, manifest_path)
    rows, details, configurations = [], [], []
    reference_sources = None
    critical = t.ppf(0.975, len(CONFIRM) - 1)
    for dataset in DATASETS:
        splits = {}
        groups = [verify_group(root, dataset, arm, manifest, splits) for arm in FAMILIES]
        require(len({splits[seed][2] for seed in DEV + CONFIRM}) == len(DEV + CONFIRM), root / dataset)
        values = []
        for arm, (protocol, frozen, results) in zip(FAMILIES, groups):
            sources = (protocol["source_sha256"], protocol["upstream_sha256"])
            if reference_sources is None:
                reference_sources = sources
            require(sources == reference_sources, root / dataset / arm)
            require(protocol["data_sha256"] == groups[0][0]["data_sha256"], root / dataset / arm)
            values.append([100 * result["test_accuracy"] for result in results])
            configurations.append(f"| {dataset} | {arm} | {frozen['trial']} | "
                                  f"{100 * frozen['val_accuracy']:.3f} | "
                                  f"`{json.dumps(frozen['config'], sort_keys=True)}` |")
        nofo, grok = values
        diffs = [a - b for a, b in zip(nofo, grok)]
        delta = statistics.mean(diffs)
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        p = 2 * t.sf(abs(delta / se), len(diffs) - 1) if se else float(delta == 0)
        means = [f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}" for v in values]
        rows.append(dict(dataset=dataset, means=means, delta=delta, margin=critical * se, p=p))
        details.extend(f"| {dataset} | {seed} | {a:.4f} | {b:.4f} | {a-b:+.4f} |"
                       for seed, a, b in zip(CONFIRM, nofo, grok))
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda row: row["p"])):
        running = max(running, min(1.0, (len(rows) - rank) * row["p"]))
        row["holm"] = running
    wins = sum(row["delta"] > 1e-12 for row in rows)
    losses = sum(row["delta"] < -1e-12 for row in rows)
    significant = sum(row["delta"] > 0 and row["holm"] < .05 for row in rows)
    lines = [
        "# 固定框架 NoFoDifformer 与 GrokFormer 的六图配对比较", "",
        f"同一 NoFo 框架取得 **{wins} 胜、{len(rows) - wins - losses} 平、{losses} 负**。"
        f"其中 {significant} 张图的正向差异通过六图 Holm 校正（α=0.05）。", "",
        "NoFo 在六图统一使用原版架构与频率增量免权重衰减规则。每图每组独立搜索 "
        "24 个候选，在三个开发划分按验证准确率选参，平局按验证损失、候选编号解决。"
        "冻结所有配置后，在十个共享确认划分上重新训练。已核对 864 次开发与 "
        "120 次确认运行。配对区间为未校正的逐图双侧 95% t 区间。"
        "同图的重复划分可共享节点，统计结果对应这里的划分和训练协议。", "",
        "| 数据集 | NoFo % | GrokFormer % | 配对差（百分点） | 95% 区间 | 双侧 p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        a, b = row["means"]
        d, m = row["delta"], row["margin"]
        lines.append(f"| {row['dataset']} | {a} | {b} | {d:+.3f} | "
                     f"[{d-m:+.3f}, {d+m:+.3f}] | {row['p']:.5g} | {row['holm']:.5g} |")
    lines.extend(["", "## 冻结配置", "",
                  "| 数据集 | 模型组 | 候选 | 开发验证准确率 % | 配置 |",
                  "|---|---|---:|---:|---|", *configurations, "",
                  "## 逐划分确认准确率", "",
                  "| 数据集 | 种子 | NoFo % | GrokFormer % | 差（百分点） |",
                  "|---|---:|---:|---:|---:|", *details, ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = render(args.results)
    output = args.output or args.results / "report.md"
    output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
