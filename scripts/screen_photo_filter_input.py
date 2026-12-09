"""Screen low-pass input feature mixing on fresh Photo splits."""
import argparse
import hashlib
import torch
from scripts.screen_nofo_multiscale import inputs
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch


from ablations.protocol import ROOT, sha256
from scripts.screen_photo_headwise import fit
from scripts.screen_photo_depth import freeze as freeze_previous
from scripts.train_nofo_candidates import read
from scripts.tune_nofo_targeted import immutable

CANDIDATES = ("headwise",)
DEV = [3001, 3002, 3003]
CONFIRM = list(range(3101, 3111))
FAMILIES = ("original", "grok", *CANDIDATES)


STRENGTHS = (0.0, 0.125, 0.25, 0.5)


def filtered_inputs(device, archive):
    graph, *rest = inputs("photo", device, archive)
    e, u, x = graph
    mu = e.reshape(-1, 1)
    if not torch.isfinite(mu).all() or mu.min() < -1e-5 or mu.max() > 2 + 1e-5:
        raise ValueError("Expected normalized Laplacian eigenvalues in [0, 2]")
    lap_x = u @ (mu * (u.transpose(0, 1) @ x))
    choices = {t: ((e, u, x - t * lap_x), *rest) for t in STRENGTHS if t != 0}
    choices[0.0] = (graph, *rest)
    return choices



def protocol(anchor, archive):
    previous = anchor / "photo"
    meta = read(previous / "protocol.json")
    frozen = read(previous / "frozen.json")
    if meta["dataset"] != "photo" or frozen != freeze_previous(previous, meta):
        raise ValueError("Photo anchor selection mismatch")
    data_hash = sha256(ROOT / "data/photo.pt")
    official_hash = sha256(archive / "upstream/model.py")
    if data_hash != meta["data_sha256"] or official_hash != meta["official_sha256"]:
        raise ValueError("Frozen data or official model differs from current inputs")
    hashes = {path: sha256(ROOT / path) for path in meta["source_sha256"]}
    if hashes != meta["source_sha256"]:
        raise ValueError("Source differs from the Photo anchor protocol")
    for path in ("scripts/screen_photo_filter_input.py",):
        hashes[path] = sha256(ROOT / path)
    configs = {arm: [dict(trial=i, arm=arm, config=frozen["selected"][arm]["config"], strength=t)
                     for i, t in enumerate(STRENGTHS)] for arm in FAMILIES}
    return dict(dataset="photo", candidates=configs, architectures=list(FAMILIES),
                dev_seeds=DEV, confirm_seeds=CONFIRM, source_sha256=hashes, data_sha256=data_hash,
                official_sha256=official_hash, frozen_sha256=sha256(previous / "frozen.json"),
                torch_version=str(torch.__version__))


def freeze(folder, meta):
    splits, winners, scores = {}, {}, {}
    for family, specs in meta["candidates"].items():
        rows = []
        for s in specs:
            group = []
            for seed in DEV:
                path = folder / "dev" / family / str(s["trial"]) / str(seed) / "result.json"
                r = read(path)
                if (r["seed"] != seed or r["stage"] != "dev" or r["arm"] != s["arm"] or r["config"] != s["config"]
                        or "test_accuracy" in r or splits.setdefault(seed, r["split_hashes"]) != r["split_hashes"]):
                    raise ValueError(path)
                group.append(r)
            rows.append(dict(s, val_accuracy=mean(r["val_accuracy"] for r in group),
                             val_loss=mean(r["val_loss"] for r in group)))
        scores[family] = rows
        winners[family] = max(rows, key=lambda r: (r["val_accuracy"], -r["val_loss"], -r["trial"]))
    primary = max(CANDIDATES, key=lambda arm: (winners[arm]["val_accuracy"], -winners[arm]["val_loss"],
                                             -CANDIDATES.index(arm)))
    return dict(selected=winners, primary=primary, scores=scores, protocol_sha256=sha256(folder / "protocol.json"))


def report(folder, frozen):
    from scripts.report_nofo_optimization import holm, link, paired_stats, row, table

    out = folder / "report.md"
    if read(folder / "confirmation_lock.json") != {"frozen_sha256": sha256(folder / "frozen.json")}:
        raise ValueError("Confirmation frozen-file hash mismatch")
    lines = ["# Photo 输入特征低频混合配对实验", "",
             "每组固定上一轮入选配置，在输入编码前使用 X−tLX，其中 t 取 0、0.125、0.25、0.5。此步骤只使用节点特征与图谱。"
             "开发种子为 3001–3003。按平均验证准确率选参，平局时依次取较低验证交叉熵及较小候选编号。"
             "三组共享十个未用于选参的划分（3101–3110）。", "",
             "## 开发候选", "", link("完整参数与源码哈希", folder / "protocol.json", out)]
    table(lines, ["架构", "号", "混合强度 t", "平均验证 %", "平均交叉熵", "入选"])
    for f in FAMILIES:
        for r in frozen["scores"][f]:
            row(lines, f, r["trial"], r["strength"],
                "%.3f" % (100*r["val_accuracy"]), "%.5f" % r["val_loss"],
                "是" if r["trial"] == frozen["selected"][f]["trial"] else "")
    results = {f: [] for f in FAMILIES}
    lines.extend(["", "## 确认划分测试准确率（%）", ""])
    table(lines, ["种子", *FAMILIES])
    for seed in CONFIRM:
        paired, cells = None, []
        for f in FAMILIES:
            spec = frozen["selected"][f]
            run = folder / "confirm" / f / str(seed)
            r = read(run / "result.json")
            if (r["stage"] != "confirm" or r["seed"] != seed or r["config"] != spec["config"]
                    or r["arm"] != spec["arm"] or (paired is not None and r["split_hashes"] != paired)
                    or sha256(run / "predictions.npz") != r["predictions_sha256"]):
                raise ValueError(run)
            paired = r["split_hashes"]
            with np.load(run / "predictions.npz", allow_pickle=False) as arr:
                for i, name in enumerate(("train", "val", "test")):
                    ix = arr[name]
                    if hashlib.sha256(ix.tobytes()).hexdigest() != paired[i]:
                        raise ValueError(run)
                    if name != "train" and abs(np.mean(arr["predictions"][ix] == arr["labels"][ix]) - r[name + "_accuracy"]) > 1e-7:
                        raise ValueError(run)
            results[f].append(100*r["test_accuracy"])
            cells.append(link("%.3f" % results[f][-1], run / "result.json", out))
        row(lines, seed, *cells)
    row(lines, "均值 ± 样本标准差", *("%.3f ± %.3f" % (mean(v), stdev(v)) for v in results.values()))
    lines.extend(["", "## 确认集配对差", "",
                  "差值单位为百分点，区间为逐项双侧 95% 配对 t 区间，两项检验作 Holm 校正。同图划分可能共享节点。"])
    table(lines, ["模型差", "平均差", "95% 区间", "双侧 p", "Holm p"])
    pairs = [(arm, base) for arm in CANDIDATES for base in ("original", "grok")]
    stats = {pair: paired_stats([x-y for x,y in zip(results[pair[0]], results[pair[1]])]) for pair in pairs}
    adjusted = holm({pair: values[3] for pair,values in stats.items()})
    for pair,(avg,lo,hi,p) in stats.items():
        row(lines, " − ".join(pair), "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % p, "%.5g" % adjusted[pair])
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_depth")
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/photo_filter_input")
    p.add_argument("--stage", choices=("dev", "confirm", "report"), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    folder = args.output / "photo"
    if args.stage == "report":
        frozen = freeze(folder, read(folder / "protocol.json"))
        if frozen != read(folder / "frozen.json"):
            raise ValueError("Frozen selection mismatch")
        report(folder, frozen)
        return
    from scripts.tune_nofo_joint import writer_lock
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder):
        meta = protocol(args.anchor, args.archive)
        immutable(folder / "protocol.json", meta)
        if args.stage == "dev":
            graphs = filtered_inputs(args.device, args.archive)
            for f in FAMILIES:
                for spec in meta["candidates"][f]:
                    for seed in DEV:
                        fit(folder / "dev" / f / str(spec["trial"]) / str(seed), "dev",
                            spec["arm"], spec["config"], seed, *graphs[spec["strength"]])
            immutable(folder / "frozen.json", freeze(folder, meta))
        else:
            frozen = freeze(folder, meta)
            if frozen != read(folder / "frozen.json"):
                raise ValueError("Frozen selection mismatch")
            immutable(folder / "confirmation_lock.json", {"frozen_sha256": sha256(folder / "frozen.json")})
            graphs = filtered_inputs(args.device, args.archive)
            for f in FAMILIES:
                spec = frozen["selected"][f]
                for seed in CONFIRM:
                    fit(folder / "confirm" / f / str(seed), "confirm", spec["arm"], spec["config"], seed, *graphs[spec["strength"]])


if __name__ == "__main__":
    main()
