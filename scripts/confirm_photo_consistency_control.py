"""Compare the selected Photo consistency penalty with a matched zero-weight control."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ablations.protocol import ROOT, sha256
from scripts.report_nofo_optimization import holm, link, paired_stats, row, table
from scripts.screen_photo_consistency import CONFIRM, FAMILIES, filtered_inputs, fit, freeze
from scripts.train_nofo_candidates import read
from scripts.tune_nofo_targeted import immutable


def plan(anchor):
    protocol = read(anchor / "protocol.json")
    selected = read(anchor / "frozen.json")
    if selected != freeze(anchor, protocol):
        raise ValueError("Anchor selection mismatch")
    frozen_hash = sha256(anchor / "frozen.json")
    if read(anchor / "confirmation_lock.json") != {"frozen_sha256": frozen_hash}:
        raise ValueError("Anchor confirmation lock mismatch")
    scores = {}
    for arm in FAMILIES:
        spec = selected["selected"][arm]
        if spec["config"]["consistency"] != 0.5:
            raise ValueError("Expected the original weight 0.5")
        scores[arm] = dict(spec, config=dict(spec["config"], consistency=0.0))
    return dict(seeds=CONFIRM, anchor_frozen_sha256=frozen_hash, controls=scores, source_sha256={
        "control": sha256(Path(__file__)),
        "training": sha256(ROOT / "scripts/screen_photo_consistency.py"),
    })


def accuracy_record(path, seed, arm, cfg):
    record = read(path / "result.json")
    arrays = path / "predictions.npz"
    if (record["seed"], record["arm"], record["stage"], record["config"]) != (seed, arm, "confirm", cfg):
        raise ValueError(path)
    if sha256(arrays) != record["predictions_sha256"]:
        raise ValueError(arrays)
    with np.load(arrays, allow_pickle=False) as arr:
        scores = {}
        for split in ("val", "test"):
            ids = arr[split]
            scores[split] = float(np.mean(arr["predictions"][ids] == arr["labels"][ids]))
            if abs(scores[split] - record[split + "_accuracy"]) > 1e-7:
                raise ValueError(arrays)
        identity = tuple((arr[name].dtype.str, arr[name].tobytes()) for name in ("labels", "train", "val", "test"))
    return 100 * scores["test"], identity


def report(anchor, root, meta):
    out = root / "report.md"
    lines = ["# Photo 一致性损失零权重对照", "",
             "沿用一致性训练实验的十个划分和相同初始化种子。两组保留每步双前向及交叉熵平均，"
             "补跑一致性权重为零的配对对照。比较是在看到上一轮结果后补充的。", ""]
    columns = [(arm, w) for arm in FAMILIES for w in (0, 0.5)]
    scores = {key: [] for key in columns}
    table(lines, ["种子", *("%s / %s" % key for key in columns)])
    for seed in CONFIRM:
        reference, cells = None, []
        for arm, w in columns:
            cfg = dict(meta["controls"][arm]["config"], consistency=w)
            folder = (anchor if w else root) / "confirm" / arm / str(seed)
            acc, identity = accuracy_record(folder, seed, arm, cfg)
            if reference is not None and identity != reference:
                raise ValueError("Split differed for seed %d" % seed)
            reference = identity
            scores[arm, w].append(acc)
            cells.append(link("%.3f" % acc, folder / "result.json", out))
        row(lines, seed, *cells)
    row(lines, "均值 ± 样本标准差", *("%.3f ± %.3f" % (mean(v), stdev(v)) for v in scores.values()))
    lines.extend(["", "配对差按划分计算，括号为逐项 95% 区间，三项检验作 Holm 校正。", ""])
    table(lines, ["比较", "差值（百分点）", "95% 区间", "Holm p"])
    differences = {arm: np.subtract(scores[arm, 0.5], scores[arm, 0]) for arm in FAMILIES}
    differences["headwise 增益 − grok 增益"] = differences["headwise"] - differences["grok"]
    stats = {name: paired_stats(values) for name, values in differences.items()}
    adjusted = holm({name: values[3] for name, values in stats.items()})
    for name, (avg, lo, hi, _) in stats.items():
        row(lines, name, "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % adjusted[name])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_consistency/photo")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/grokformer_reproduction")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/photo_consistency_control/photo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", choices=("confirm", "report"), required=True)
    args = parser.parse_args()
    meta = plan(args.anchor)
    if args.stage == "report":
        if read(args.output / "protocol.json") != meta:
            raise ValueError("Control protocol mismatch")
        report(args.anchor, args.output, meta)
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
            for seed in CONFIRM:
                fit(args.output / "confirm" / arm / str(seed), "confirm", arm, spec["config"], seed,
                    *graphs[spec["strength"]])


if __name__ == "__main__":
    main()
