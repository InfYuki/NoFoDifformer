"""Screen propagation depth and historical Photo configurations on fresh splits."""
import argparse
import hashlib
import shlex
from scripts.screen_nofo_multiscale import inputs
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch


from ablations.protocol import ROOT, sha256
from scripts.screen_photo_headwise import fit
from scripts.screen_photo_dropout import freeze as freeze_previous
from scripts.train_nofo_candidates import read
from scripts.tune_nofo_targeted import immutable

CANDIDATES = ("headwise",)
DEV = [2801, 2802, 2803]
CONFIRM = list(range(2901, 2911))
FAMILIES = ("original", "grok", *CANDIDATES)


def manual_config(arm, base, run_sh):
    """Take the active three-layer NoFo or published-comparator command."""
    module = "scripts.train_org" if arm == "grok" else "scripts.train"
    for number, line in enumerate(run_sh.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.lstrip().startswith("python "):
            continue
        tokens = shlex.split(line, comments=True)
        if tokens[:3] != ["python", "-m", module]:
            continue
        fields = dict(zip(tokens[3::2], tokens[4::2]))
        if fields.get("--dataset") != "photo":
            continue
        if arm != "grok" and fields.get("--nlayer") != "3":
            continue
        cfg = {k: type(v)(fields["--" + k]) if "--" + k in fields else v
               for k, v in base.items()}
        cfg.update(epoch=base["epoch"], patience=base["patience"])
        return cfg, "scripts/run.sh L%d" % number
    raise ValueError("Historical Photo configuration missing for " + arm)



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
    for path in ("scripts/screen_photo_depth.py", "scripts/run.sh"):
        hashes[path] = sha256(ROOT / path)
    configs = {}
    for arm in FAMILIES:
        base = frozen["selected"][arm]["config"]
        manual, source = manual_config(arm, base, ROOT / "scripts/run.sh")
        candidates = [(dict(base, nlayer=depth), "固定其余参数") for depth in (1, 2, 3)]
        candidates.append((manual, source))
        if len({tuple(sorted(config.items())) for config, _ in candidates}) != 4:
            raise ValueError("Duplicate Photo configurations for " + arm)
        configs[arm] = [dict(trial=i, arm=arm, config=cfg, source=label)
                        for i, (cfg, label) in enumerate(candidates)]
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
    lines = ["# Photo 传播深度与历史配置配对实验", "",
             "每组在上一轮入选配置上单独比较 1、2、3 个传播层，并加入一组历史手调参数。历史候选保留相同训练轮数和早停预算。"
             "开发种子为 2801–2803。按平均验证准确率选参，平局时依次取较低验证交叉熵及较小候选编号。"
             "三组共享十个未用于选参的划分（2901–2910）。", "",
             "## 开发候选", "", link("完整参数与源码哈希", folder / "protocol.json", out)]
    table(lines, ["架构", "号", "来源", "传播层数", "平均验证 %", "平均交叉熵", "入选"])
    for f in FAMILIES:
        for r in frozen["scores"][f]:
            row(lines, f, r["trial"], r["source"], r["config"]["nlayer"],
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
    p.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_dropout")
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/photo_depth")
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
            graph = inputs("photo", args.device, args.archive)
            for f in FAMILIES:
                for spec in meta["candidates"][f]:
                    for seed in DEV:
                        fit(folder / "dev" / f / str(spec["trial"]) / str(seed), "dev",
                            spec["arm"], spec["config"], seed, *graph)
            immutable(folder / "frozen.json", freeze(folder, meta))
        else:
            frozen = freeze(folder, meta)
            if frozen != read(folder / "frozen.json"):
                raise ValueError("Frozen selection mismatch")
            immutable(folder / "confirmation_lock.json", {"frozen_sha256": sha256(folder / "frozen.json")})
            graph = inputs("photo", args.device, args.archive)
            for f in FAMILIES:
                spec = frozen["selected"][f]
                for seed in CONFIRM:
                    fit(folder / "confirm" / f / str(seed), "confirm", spec["arm"], spec["config"], seed, *graph)


if __name__ == "__main__":
    main()
