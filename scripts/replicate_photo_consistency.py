"""Replicate the Photo consistency experiment on 24 fresh paired splits."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ablations.protocol import ROOT, sha256
from scripts.report_nofo_optimization import holm, link, paired_stats, row, table
from scripts.screen_photo_consistency import FAMILIES, filtered_inputs, fit
from scripts.train_nofo_candidates import read
from scripts.confirm_photo_consistency_control import accuracy_record, plan as control_plan
from scripts.tune_nofo_targeted import immutable


SEEDS = list(range(4401, 4425))
WEIGHTS = (0.0, 0.5)


def plan(anchor):
    meta = control_plan(anchor)
    meta.update(seeds=SEEDS, weights=list(WEIGHTS),
                primary="headwise 0.5 - grok 0.5",
                source_sha256=dict(meta["source_sha256"], replication=sha256(Path(__file__))))
    return meta



def report(root, meta):
    out = root / "report.md"
    lines = ["# Photo 一致性损失独立复验", "",
             "两种架构在 24 个新划分上比较权重 0 和 0.5。两组保留每步双前向及交叉熵平均。"
             "主比较为两种架构均使用开发阶段入选的权重 0.5。", ""]
    columns = [(arm, w) for arm in FAMILIES for w in WEIGHTS]
    scores = {key: [] for key in columns}
    table(lines, ["种子", *("%s / %s" % key for key in columns)])
    for seed in SEEDS:
        reference, cells = None, []
        for arm, w in columns:
            cfg = dict(meta["controls"][arm]["config"], consistency=w)
            folder = root / "confirm" / arm / str(seed) / str(w)
            acc, identity = accuracy_record(folder, seed, arm, cfg)
            if reference is not None and identity != reference:
                raise ValueError("Split differed for seed %d" % seed)
            reference = identity
            scores[arm, w].append(acc)
            cells.append(link("%.3f" % acc, folder / "result.json", out))
        row(lines, seed, *cells)
    row(lines, "均值 ± 样本标准差", *("%.3f ± %.3f" % (mean(v), stdev(v)) for v in scores.values()))
    lines.extend(["", "配对差按划分计算，括号为逐项 95% 区间，五项检验作 Holm 校正。", ""])
    table(lines, ["比较", "差值（百分点）", "95% 区间", "Holm p"])
    differences = {arm: np.subtract(scores[arm, 0.5], scores[arm, 0]) for arm in FAMILIES}
    differences["headwise 增益 − grok 增益"] = differences["headwise"] - differences["grok"]
    differences["headwise 0.5 − grok 0.5"] = np.subtract(scores["headwise", 0.5], scores["grok", 0.5])
    differences["headwise 0.5 − grok 0"] = np.subtract(scores["headwise", 0.5], scores["grok", 0])
    stats = {name: paired_stats(values) for name, values in differences.items()}
    adjusted = holm({name: values[3] for name, values in stats.items()})
    for name, (avg, lo, hi, _) in stats.items():
        row(lines, name, "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % adjusted[name])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_consistency/photo")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/grokformer_reproduction")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/photo_consistency_replication/photo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", choices=("confirm", "report"), required=True)
    args = parser.parse_args()
    meta = plan(args.anchor)
    if args.stage == "report":
        if read(args.output / "protocol.json") != meta:
            raise ValueError("Control protocol mismatch")
        report(args.output, meta)
        return
    from scripts.tune_nofo_joint import writer_lock

    anchor_protocol = read(args.anchor / "protocol.json")
    if (sha256(ROOT / "data/photo.pt") != anchor_protocol["data_sha256"]
            or sha256(args.archive / "upstream/model.py") != anchor_protocol["official_sha256"]):
        raise ValueError("Anchor data or GrokFormer source changed")
    args.output.mkdir(parents=True, exist_ok=True)
    with writer_lock(args.output):
        immutable(args.output / "protocol.json", meta)
        graphs = filtered_inputs(args.device, args.archive)
        for arm, spec in meta["controls"].items():
            for seed in SEEDS:
                for weight in WEIGHTS:
                    fit(args.output / "confirm" / arm / str(seed) / str(weight), "confirm", arm,
                        dict(spec["config"], consistency=weight), seed, *graphs[spec["strength"]])


if __name__ == "__main__":
    main()
