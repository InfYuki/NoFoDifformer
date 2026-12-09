"""Recompute the frozen logit-filter selection and paired six-graph comparisons."""
import argparse
import math
import re
from pathlib import Path
from statistics import mean, stdev

from scripts.report_nofo_band_decay import SEEDS, audited_scores
from scripts.report_nofo_fixed import DATASETS, digest, read, require
from scripts.report_nofo_optimization import holm, paired_stats, row, table


GRID = (0.0, -0.5, -0.25, 0.125, 0.25, 0.5)
ORDER = ("max mean validation accuracy", "min mean validation CE", "min absolute strength", "grid order")
ARMS = ("band_residual", "band_no_decay", "filtered", "grok")
NAMES = ("基础 NoFo", "仅频率增量免衰减", "仅输出滤波", "固定 GrokFormer")
RETUNED = {"cora", "pubmed", "actor"}


def check_weight_hash(folder, recorded):
    require(isinstance(recorded, str) and re.fullmatch(r"[0-9a-f]{64}", recorded), folder)
    weight = folder / "best.pt"
    if weight.exists():
        require(digest(weight) == recorded, weight)
        return 1
    return 0


def correct_count(score, n, context):
    require(type(n) is int and n > 0 and type(score) in (int, float) and 0 <= score <= 1, context)
    count = round(score * n)
    require(math.isclose(score, count / n, abs_tol=1e-7, rel_tol=0), context)
    return count


def validate_score(score, n, context):
    require(type(score["ce"]) in (int, float) and math.isfinite(score["ce"]) and score["ce"] >= 0,
            context)
    return correct_count(score["accuracy"], n, context)


def verify_selection(dataset, selected, config, validation_size, decay, probe):
    archive = "nofo_band_retune" if dataset in RETUNED else "nofo_operators"
    folder = decay.parent / archive / dataset / "band_residual"
    frozen_path = folder / "frozen.json"
    winner = read(frozen_path)
    require(winner["arm"] == "band_residual" and winner["config"] == config["nofo"]
            and digest(frozen_path) == selected["nofo_frozen_sha256"] == config["nofo_frozen_sha256"]
            and digest(folder / "protocol.json") == winner["protocol_sha256"]
            and selected["data_sha256"] == config["data_sha256"]
            and winner["trial"] == selected["trial"], frozen_path)
    seeds = list(range(8101, 8104) if dataset in RETUNED else range(7101, 7104))
    runs = selected["dev_runs"]
    require(seeds == winner["dev_seeds"] == [r["seed"] for r in runs], frozen_path)
    weight_checks = 0
    for run in runs:
        path = folder / "trials" / f"{winner['trial']:03d}" / str(run["seed"])
        original = read(path / "result.json")
        require(original["config"] == winner["config"] and original["arm"] == winner["arm"]
                and original["seed"] == run["seed"] and "test_accuracy" not in original
                and original["split_hashes"][1] == run["validation_sha256"], path)
        grid = run["grid_scores"]
        require(len(grid) == len(GRID), path)
        counts = [validate_score(score, validation_size, path) for score in grid]
        require(counts[0] == correct_count(original["val_accuracy"], validation_size, path), path)
        weight_checks += check_weight_hash(path, run["checkpoint_sha256"])
        if probe is not None:
            entry = probe[dataset]
            old = next(r for r in entry["runs"] if r["seed"] == run["seed"])
            require(entry["frozen_sha256"] == selected["nofo_frozen_sha256"]
                    and old["checkpoint_sha256"] == run["checkpoint_sha256"]
                    and old["validation_sha256"] == run["validation_sha256"]
                    and old["validation_nodes"] == validation_size, path)

    candidates = selected["candidates"]
    require(tuple(c["t"] for c in candidates) == GRID, frozen_path)
    for i, candidate in enumerate(candidates):
        for metric in ("accuracy", "ce"):
            measured = mean(run["grid_scores"][i][metric] for run in runs)
            require(math.isclose(measured, candidate[metric], rel_tol=1e-12, abs_tol=1e-12), frozen_path)
    best = min(candidates, key=lambda c: (-c["accuracy"], c["ce"], abs(c["t"])))
    require(best["t"] == selected["t"], frozen_path)
    return weight_checks


def audit(output, decay):
    frozen_path, confirm_path, protocol_path = output / "frozen.json", output / "confirmation.json", decay / "protocol.json"
    frozen, confirm, protocol = (read(p) for p in (frozen_path, confirm_path, protocol_path))
    rule = frozen["rule"]
    require(tuple(rule["grid"]) == GRID and tuple(rule["selection"]) == ORDER
            and tuple(rule["confirm_seeds"]) == SEEDS and rule["min_row_mass"] == 1e-4
            and set(frozen["datasets"]) == set(confirm["datasets"]) == set(DATASETS)
            and confirm["frozen_sha256"] == digest(frozen_path)
            and confirm["decay_protocol_sha256"] == digest(protocol_path)
            and frozen["archive_sha256"] == protocol["sources"]["upstream/model.py"], confirm_path)
    scores = audited_scores(decay)
    probe_path = decay / "validation_probe.json"
    probe = read(probe_path)["datasets"] if probe_path.is_file() else None
    weights_checked = 0
    for ds in DATASETS:
        counts_path = decay / ds / "class_counts.json"
        counts = read(counts_path)
        selected, result, config = frozen["datasets"][ds], confirm["datasets"][ds], protocol["datasets"][ds]
        require(set(counts) == set(map(str, SEEDS)) and result["t"] == selected["t"]
                and tuple(r["seed"] for r in result["runs"]) == SEEDS, confirm_path)
        validation_sizes = {sum(c["valid"]) for c in counts.values()}
        require(len(validation_sizes) == 1, counts_path)
        weights_checked += verify_selection(ds, selected, config, validation_sizes.pop(), decay, probe)
        scores[ds, "filtered"] = []
        for i, run in enumerate(result["runs"]):
            seed, n = run["seed"], run["test_nodes"]
            require(n == sum(counts[str(seed)]["test"]), counts_path)
            filtered_count = validate_score(run["filtered"], n, confirm_path)
            scores[ds, "filtered"].append(filtered_count / n)
            for arm, hash_key in (("band_residual", "band_sha256"), ("grok", "grok_sha256")):
                path = decay / ds / arm / str(seed)
                archived = read(path / "result.json")
                require(run["split_hashes"] == archived["split_hashes"], path)
                count = validate_score(run[arm], n, confirm_path)
                require(count == correct_count(scores[ds, arm][i], n, path), path)
                scores[ds, arm][i] = count / n
                weights_checked += check_weight_hash(path, run[hash_key])
            count = correct_count(scores[ds, "band_no_decay"][i], n, counts_path)
            scores[ds, "band_no_decay"][i] = count / n
            if result["t"] == 0:
                require(run["band_residual"] == run["filtered"], confirm_path)
    comparisons = {}
    for arm, reference in (("band_no_decay", "band_residual"), ("filtered", "band_residual"), ("filtered", "grok")):
        differences = {ds: [100 * (a - b) for a, b in zip(scores[ds, arm], scores[ds, reference])]
                       for ds in DATASETS}
        family = {ds: paired_stats(differences[ds]) for ds in DATASETS}
        comparisons[arm, reference] = family
        if arm == "filtered":
            reported = confirm["comparisons"][reference]
            require(set(reported) == set(DATASETS), confirm_path)
            adjusted = holm({ds: s[3] for ds, s in family.items()})
            for ds, (delta, low, high, p) in family.items():
                item = reported[ds]
                expected = (delta, low, high, p, adjusted[ds])
                observed = (item["mean_delta_pp"], *item["ci95_pp"], item["p"], item["p_holm"])
                require(len(observed) == len(expected) and all(math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)
                        for a, b in zip(observed, expected)), confirm_path)
    return frozen, scores, comparisons, weights_checked


def render(output, decay):
    frozen, scores, stats, weights = audit(output, decay)
    lines = ["# 冻结 NoFo 输出滤波与频率免衰减的配对比较", "",
             "基础 NoFo 在每图的历史开发划分上已有三个获选检查点。第一阶段在同一组检查点上，"
             "对六档输出滤波强度分别计算验证准确率及交叉熵，共 108 次强度评分。"
             "逐图以平均验证准确率最高者入选，平局时依次取交叉熵较低者、绝对强度较小者、网格顺序靠前者。"
             "第二阶段冻结强度，在种子 9201–9210 上对基础 NoFo 的相同检查点加装滤波。"
             "零强度保留原始 logits。免衰减组单独训练。固定 GrokFormer 和基础 NoFo 均沿用冻结配置，"
             "额外六档校准属于输出滤波组的开发预算。", "",
             "## 测试准确率", "", "单位为 %，各格为十个划分的均值 ± 样本标准差。"]
    table(lines, ["数据集", "冻结强度 t", *NAMES])
    for ds in DATASETS:
        row(lines, ds, f"{frozen['datasets'][ds]['t']:g}",
            *(f"{100*mean(scores[ds, arm]):.3f} ± {100*stdev(scores[ds, arm]):.3f}" for arm in ARMS))
    lines.extend(["", "## 两种改动相对基础 NoFo 的配对差异", "",
                  "差值单位为百分点，区间为逐项 95% 配对 t 区间。附加 Holm 校正将两个候选在六张图上的十二项双侧检验合为一组。"])
    table(lines, ["数据集", "改动", "配对均差", "95% 区间", "双侧 p", "十二项 Holm p"])
    adjusted = holm({(ds, arm): stats[arm, "band_residual"][ds][3]
                     for ds in DATASETS for arm in ("band_no_decay", "filtered")})
    for ds in DATASETS:
        for arm, label in zip(("band_no_decay", "filtered"), NAMES[1:3]):
            delta, lo, hi, p = stats[arm, "band_residual"][ds]
            row(lines, ds, label, f"{delta:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{p:.5g}", f"{adjusted[ds, arm]:.5g}")
    lines.extend(["", "## 仅输出滤波相对固定 GrokFormer 的配对差异", "",
                  "在六张图内作 Holm 校正，区间为逐项 95% 配对 t 区间，差值单位为百分点。"])
    table(lines, ["数据集", "配对均差", "95% 区间", "双侧 p", "六项 Holm p"])
    family = stats["filtered", "grok"]
    adjusted = holm({ds: s[3] for ds, s in family.items()})
    for ds, (delta, lo, hi, p) in family.items():
        row(lines, ds, f"{delta:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{p:.5g}", f"{adjusted[ds]:.5g}")
    lines.extend(["", "## 核验与划分", "",
                  "报告从逐种子验证记录复算冻结强度，核对归档配置、协议和冻结文件哈希。确认阶段逐种子核对训练、"
                  "验证及测试索引哈希，并以测试节点数还原正确个数，复核基础 NoFo 与 GrokFormer 的回放结果。"
                  f"开发与确认共记录 138 个检查点哈希，本次直接读取可用权重并复算其中 {weights} 个。"
                  "各图采用历史训练类别配额，少数类别可能只出现在训练集。同图的随机划分可能共享节点。"
                  "逐图强度与回放原始记录见[冻结文件](frozen.json)和[确认记录](confirmation.json)。",
                  "", "## 逐种子测试准确率（%）"])
    table(lines, ["数据集", "种子", *NAMES])
    for ds in DATASETS:
        for i, seed in enumerate(SEEDS):
            row(lines, ds, seed, *(f"{100*scores[ds, arm][i]:.4f}" for arm in ARMS))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decay", type=Path, required=True)
    args = parser.parse_args()
    path = args.output / "report.md"
    path.write_text(render(args.output, args.decay), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
