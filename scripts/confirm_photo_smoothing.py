"""Confirm frozen Photo probability smoothing choices on ten new paired splits."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ablations.protocol import ROOT, get_split, sha256
from scripts.report_nofo_optimization import holm, link, paired_stats, row, table
from scripts.screen_photo_ensemble import ARMS, RESTARTS, fit_restart, metrics, protocol, summarize
from scripts.screen_photo_filter_input import filtered_inputs
from scripts.screen_photo_probability_smoothing import RAW, averaging_matrix
from scripts.train_nofo_candidates import read
from scripts.tune_nofo_targeted import immutable
from scripts.verify_nofo_confirmation import archive_predictions


SEEDS = tuple(range(3301, 3311))
WEIGHTS = {"headwise": {"single": 0.25, "ensemble": 0.125},
           "grok": {"single": 0.25, "ensemble": 0.25}}


def report(root, meta):
    out = root / "report.md"
    lines = ["# Photo 邻域概率平均的独立确认", "",
             "沿用验证集冻结的模型参数和邻域权重。各模型在十个新划分上训练三次。"
             "使用第一次训练作为单模型对照，使用三次类别概率的等权均值作为集成。"
             "比较每种预测在邻域混合前后的测试准确率，孤立节点保留原预测。", "",
             link("冻结参数和邻域权重", root / "protocol.json", out), ""]
    adj = averaging_matrix(RAW)
    scores = {(a, mode, method): [] for a in ARMS for mode in ("single", "ensemble")
              for method in ("raw", "smooth")}
    table(lines, ["划分", *(" / ".join(key) for key in scores)])
    for seed in SEEDS:
        folder = root / str(seed)
        summarize(folder, seed, meta["config"], meta["strengths"])
        with np.load(folder / "split.npz", allow_pickle=False) as arr:
            idx = arr["test"]
            labels = arr["labels"][idx]
        for arm in ARMS:
            members = []
            for restart in RESTARTS:
                with np.load(folder / arm / str(restart) / "probabilities.npz", allow_pickle=False) as arr:
                    members.append(arr["probabilities"])
            for mode, p in (("single", members[0]), ("ensemble", np.mean(members, axis=0))):
                t = meta["weights"][arm][mode]
                for method, values in (("raw", p[idx]), ("smooth", (1-t)*p[idx] + t*(adj @ p)[idx])):
                    scores[arm, mode, method].append(100 * metrics(values, labels)["accuracy"])
        row(lines, link(str(seed), folder / "split.npz", out), *("%.3f" % v[-1] for v in scores.values()))
    row(lines, "均值 ± 样本标准差", *("%.3f ± %.3f" % (mean(v), stdev(v)) for v in scores.values()))
    lines.extend(["", "## 配对差", "", "差值单位为百分点。区间为逐项 95% 配对 t 区间，六项检验作 Holm 校正。", ""])
    table(lines, ["比较", "均值差", "95% 区间", "Holm p"])
    pairs = [((a, m, "smooth"), (a, m, "raw")) for a in ARMS for m in ("single", "ensemble")]
    pairs.extend((("headwise", m, "smooth"), ("grok", m, "smooth")) for m in ("single", "ensemble"))
    stats = {pair: paired_stats(np.subtract(scores[pair[0]], scores[pair[1]])) for pair in pairs}
    adjusted = holm({pair: values[3] for pair, values in stats.items()})
    for pair, (avg, lo, hi, _) in stats.items():
        row(lines, " − ".join(" / ".join(k) for k in pair), "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi),
            "%.5g" % adjusted[pair])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("confirm", "report"), required=True)
    parser.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_filter_input")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/grokformer_reproduction")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/photo_smoothing")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.output / "photo"
    if args.stage == "report":
        meta = read(root / "protocol.json")
        if meta["split_seeds"] != list(SEEDS) or meta["weights"] != WEIGHTS or meta["raw_sha256"] != sha256(RAW):
            raise ValueError("Unexpected split, weights, or raw graph")
        report(root, meta)
        return
    from scripts.tune_nofo_joint import writer_lock

    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        meta = protocol(args.anchor, args.archive)
        meta.update(split_seeds=list(SEEDS), weights=WEIGHTS, raw_sha256=sha256(RAW))
        for path in (Path(__file__), ROOT / "scripts/screen_photo_probability_smoothing.py"):
            meta["source_sha256"][path.resolve().relative_to(ROOT).as_posix()] = sha256(path)
        immutable(root / "protocol.json", meta)
        graphs = filtered_inputs(args.device, args.archive)
        _, labels_cpu, _, _ = graphs[0.0]
        for seed in SEEDS:
            folder = root / str(seed)
            folder.mkdir(exist_ok=True)
            split = get_split(labels_cpu, int(labels_cpu.max()) + 1, seed)
            arrays = {key: ids.numpy() for key, ids in zip(("train", "val", "test"), split)}
            arrays["labels"] = labels_cpu.numpy()
            path = folder / "split.npz"
            if not path.exists():
                archive_predictions(path, arrays)
            else:
                with np.load(path, allow_pickle=False) as saved:
                    if any(not np.array_equal(saved[key], value) for key, value in arrays.items()):
                        raise ValueError(path)
            for arm in ARMS:
                t = meta["strengths"][arm]
                for restart in RESTARTS:
                    fit_restart(folder / arm / str(restart), arm, meta["config"][arm], seed, restart, split, t, *graphs[t])


if __name__ == "__main__":
    main()
