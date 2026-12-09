"""Paired Photo screen using manual and historical model configurations."""
import argparse
import hashlib
import shlex
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ablations.protocol import ROOT, sha256
from models.nofo_latent import CANDIDATES
from scripts.screen_nofo_latent import fit, inputs, protocol as historical_protocol
from scripts.train_nofo_candidates import read
from scripts.tune_nofo_targeted import effective_key, immutable

DEV = [1801, 1802, 1803]
CONFIRM = list(range(1901, 1911))
FAMILIES = ("original", "latent", "grok")


def candidates(history, run_sh):
    pools = {}
    for method, module in (("nofo", "scripts.train"), ("grok", "scripts.train_org")):
        anchor = history[method]["config"]
        entries = [dict(config=anchor, sources=["historical"])]
        for number, line in enumerate(run_sh.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.lstrip().startswith("python "):
                continue
            tokens = shlex.split(line, comments=True)
            if tokens[:3] != ["python", "-m", module]:
                continue
            fields = dict(zip(tokens[3::2], tokens[4::2]))
            if fields.get("--dataset") != "photo":
                continue
            cfg = anchor.copy()
            for k, default in anchor.items():
                if "--" + k in fields and k not in ("epoch", "patience"):
                    cfg[k] = type(default)(fields["--" + k])
            match = next((e for e in entries if effective_key(method, cfg) == effective_key(method, e["config"])), None)
            if match is None:
                match = dict(config=cfg, sources=[])
                entries.append(match)
            match["sources"].append("scripts/run.sh L%d" % number)
        if not any("scripts/run.sh " in s for e in entries for s in e["sources"]):
            raise ValueError("No active Photo command for " + module)
        # Match the two-anchor budget using the distinct manual command closest
        # to the historical validation winner. Source order breaks ties.
        manual = [entry for entry in entries[1:]]
        if not manual:
            raise ValueError("No distinct Photo manual alternative for " + module)
        def distance(entry):
            return sum(entry["config"][k] != v for k, v in anchor.items())
        pools[method] = [entries[0], min(manual, key=distance)]
    if len(pools["nofo"]) != 2:
        raise ValueError("Expected two distinct Photo NoFo starting configurations")
    result = {}
    for family in FAMILIES:
        rows = []
        arms = CANDIDATES if family == "latent" else [family]
        for scale in (1., .5, .75, 1.25):
            for entry in pools["grok" if family == "grok" else "nofo"]:
                for arm in arms:
                    cfg = dict(entry["config"], lr=entry["config"]["lr"] * scale)
                    if any(effective_key(arm, cfg) == effective_key(r["arm"], r["config"]) for r in rows):
                        continue
                    rows.append(dict(arm=arm, config=cfg, lr_scale=scale, sources=entry["sources"], trial=len(rows)))
            if len(rows) >= 4:
                break
        if len(rows) != 4:
            raise ValueError("Expected four distinct candidates per family")
        result[family] = rows
    return result


def protocol(archive):
    meta = historical_protocol("photo", archive)
    run_sh = ROOT / "scripts/run.sh"
    meta.update(dev_seeds=DEV, confirm_seeds=CONFIRM, architectures=["original", *CANDIDATES, "grok"],
                candidates=candidates(meta["history"], run_sh))
    for path in ("scripts/run.sh", "scripts/screen_photo_latent.py"):
        meta["source_sha256"][path] = sha256(ROOT / path)
    return meta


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
    return dict(selected=winners, scores=scores, protocol_sha256=sha256(folder / "protocol.json"))


def report(folder, frozen):
    from scripts.report_nofo_optimization import holm, link, paired_stats, row, table

    out = folder / "report.md"
    if read(folder / "confirmation_lock.json") != {"frozen_sha256": sha256(folder / "frozen.json")}:
        raise ValueError("Confirmation frozen-file hash mismatch")
    lines = ["# Photo 隐层模型配对复验", "",
             "开发种子 1801–1803 上，三组各比较四个候选。NoFo 使用历史验证冠军和手工参数；"
             "隐层组分别评估宽度 32、64，原版在两套参数上各评估两档学习率。"
             "GrokFormer 也在两套参数上各评估两档学习率。手工配置取与历史冠军不同、且变更字段最少的生效命令；平局按源码先后。轮数上限及早停耐心取自历史协议。"
             "各组独立按平均验证准确率、较低验证交叉熵、候选编号冻结。确认使用新种子 1901–1910。", "",
             "## 开发候选", "", link("完整配置与来源哈希", folder / "protocol.json", out)]
    table(lines, ["组", "号", "模型", "来源", "学习率倍数", "平均验证 %", "平均交叉熵", "入选"])
    for f in FAMILIES:
        for r in frozen["scores"][f]:
            row(lines, f, r["trial"], r["arm"], "、".join(r["sources"]), r["lr_scale"],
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
    lines.extend(["", "## 隐层模型相对基线的配对差", "",
                  "差值单位为百分点，区间为逐项双侧 95% 配对 t 区间，两项检验作 Holm 校正。同图划分可能共享节点。"])
    table(lines, ["基线", "平均差", "95% 区间", "双侧 p", "Holm p"])
    stats = {f: paired_stats([a-b for a,b in zip(results["latent"], results[f])]) for f in ("original", "grok")}
    adjusted = holm({f: v[3] for f,v in stats.items()})
    for f,(avg,lo,hi,p) in stats.items():
        row(lines, f, "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % p, "%.5g" % adjusted[f])
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/photo_latent")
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
        meta = protocol(args.archive)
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
