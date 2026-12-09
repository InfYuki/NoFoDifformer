"""Compare learned raw and neighborhood-residual feature fusion on Photo."""
import argparse
import hashlib
import torch
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch


from ablations.protocol import ROOT, accuracy, get_split, seed_all, sha256
import math
import os
from torch.nn import functional as F
from models.nofo_feature_fusion import build_candidate
from scripts.verify_nofo_confirmation import archive_predictions
from scripts.screen_nofo_multiscale import inputs
from scripts.screen_photo_filter_input import freeze as freeze_previous
from scripts.train_nofo_candidates import model_for, read, write
from scripts.tune_nofo_targeted import immutable

CANDIDATES = ("feature_fusion",)
DEV = [3801, 3802, 3803]
CONFIRM = list(range(3901, 3911))
FAMILIES = ("headwise", "grok", *CANDIDATES)


def feature_inputs(device, archive):
    graph, *rest = inputs("photo", device, archive)
    e, u, x = graph
    residual = -u @ (e.reshape(-1, 1) * (u.transpose(0, 1) @ x))
    if not torch.isfinite(residual).all():
        raise ValueError("Nonfinite Photo neighborhood residual")
    augmented = (e, u, torch.cat((x, residual), dim=1))
    return {"headwise": (graph, *rest), "grok": (graph, *rest), "feature_fusion": (augmented, *rest)}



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
    for path in ("scripts/screen_photo_feature_fusion.py", "models/nofo_feature_fusion.py"):
        hashes[path] = sha256(ROOT / path)
    configs = {}
    for arm in FAMILIES:
        selected = frozen["selected"]["grok" if arm == "grok" else "headwise"]
        base = selected["config"]
        configs[arm] = [dict(trial=i, arm=arm, config=dict(base, lr=rate), strength=0.0)
                        for i, rate in enumerate((0.003, 0.005, 0.0075, 0.01))]
    return dict(dataset="photo", candidates=configs, architectures=list(FAMILIES),
                dev_seeds=DEV, confirm_seeds=CONFIRM, source_sha256=hashes, data_sha256=data_hash,
                official_sha256=official_hash, frozen_sha256=sha256(previous / "frozen.json"),
                torch_version=str(torch.__version__))


def fit(folder, stage, arm, cfg, seed, graph, labels_cpu, y, grok):
    split = get_split(labels_cpu, int(labels_cpu.max()) + 1, seed)
    hashes = [hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in split]
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    identity = dict(stage=stage, seed=seed, arm=arm, config=cfg, split_hashes=hashes)
    if result.exists():
        old = read(result)
        if any(old[k] != v for k, v in identity.items()) or old["checkpoint_sha256"] != sha256(folder / "best.pt"):
            raise ValueError(result)
        if (stage == "confirm") != ("test_accuracy" in old):
            raise ValueError(result)
        if stage == "confirm" and old["predictions_sha256"] != sha256(folder / "predictions.npz"):
            raise ValueError(result)
        return old
    seed_all(seed)
    dims = (int(labels_cpu.max()) + 1, graph[2].size(1), y.device)
    if arm in ("headwise", "feature_fusion"):
        net = build_candidate(arm, cfg, *dims)
    else:
        net = model_for(arm, cfg, *dims, grok)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va, te = [v.to(y.device) for v in split]
    best, lowest_ce, stale = -1, float("inf"), 0
    for step in range(1, cfg["epoch"] + 1):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(*graph)[tr], y[tr]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val = net(*graph)[va]
            ce, acc = F.cross_entropy(val, y[va]).item(), accuracy(val, y[va])
        if not math.isfinite(ce):
            raise ValueError("Nonfinite validation loss: %s" % folder)
        if acc > best:
            best, epoch, selected_ce = acc, step, ce
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ce < lowest_ce:
            lowest_ce, stale = ce, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    temp = folder / ("best.%d.tmp" % os.getpid())
    torch.save(state, temp)
    temp.replace(folder / "best.pt")
    record = dict(identity, epochs=step, epoch=epoch, val_accuracy=best, val_loss=selected_ce,
                  parameters=sum(p.numel() for p in net.parameters()), checkpoint_sha256=sha256(folder / "best.pt"))
    if stage == "confirm":
        net.load_state_dict(state)
        with torch.no_grad():
            logits = net(*graph)
            if not torch.isfinite(logits).all() or accuracy(logits[va], y[va]) != best:
                raise ValueError("Checkpoint replay mismatch at %s" % folder)
            record["test_accuracy"] = accuracy(logits[te], y[te])
            preds = logits.argmax(-1).cpu().numpy()
        arrays = {"predictions": preds, "labels": labels_cpu.numpy()}
        arrays.update({key: ids.numpy() for key, ids in zip(("train", "val", "test"), split)})
        archive_predictions(folder / "predictions.npz", arrays)
        record["predictions_sha256"] = sha256(folder / "predictions.npz")
    write(result, record)
    print(stage, folder.parent.parent.parent.name, arm, seed, best, record.get("test_accuracy", ""), flush=True)
    return record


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
    lines = ["# Photo 可学习邻域特征融合的配对实验", "",
             "改版在原始特征旁加入负归一化拉普拉斯特征，额外投影权重初始化为零。对照使用原始特征。三组各搜索相同四档学习率。"
             "开发种子为 3801–3803。按平均验证准确率选参，平局时依次取较低验证交叉熵及较小候选编号。"
             "三组共享十个未用于选参的划分（3901–3910）。", "",
             "## 开发候选", "", link("完整参数与源码哈希", folder / "protocol.json", out)]
    table(lines, ["架构", "号", "学习率", "平均验证 %", "平均交叉熵", "入选"])
    for f in FAMILIES:
        for r in frozen["scores"][f]:
            row(lines, f, r["trial"], r["config"]["lr"],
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
    pairs = [(arm, base) for arm in CANDIDATES for base in ("headwise", "grok")]
    stats = {pair: paired_stats([x-y for x,y in zip(results[pair[0]], results[pair[1]])]) for pair in pairs}
    adjusted = holm({pair: values[3] for pair,values in stats.items()})
    for pair,(avg,lo,hi,p) in stats.items():
        row(lines, " − ".join(pair), "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % p, "%.5g" % adjusted[pair])
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_filter_input")
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/photo_feature_fusion")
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
            graphs = feature_inputs(args.device, args.archive)
            for f in FAMILIES:
                for spec in meta["candidates"][f]:
                    for seed in DEV:
                        fit(folder / "dev" / f / str(spec["trial"]) / str(seed), "dev",
                            spec["arm"], spec["config"], seed, *graphs[spec["arm"]])
            immutable(folder / "frozen.json", freeze(folder, meta))
        else:
            frozen = freeze(folder, meta)
            if frozen != read(folder / "frozen.json"):
                raise ValueError("Frozen selection mismatch")
            immutable(folder / "confirmation_lock.json", {"frozen_sha256": sha256(folder / "frozen.json")})
            graphs = feature_inputs(args.device, args.archive)
            for f in FAMILIES:
                spec = frozen["selected"][f]
                for seed in CONFIRM:
                    fit(folder / "confirm" / f / str(seed), "confirm", spec["arm"], spec["config"], seed, *graphs[spec["arm"]])


if __name__ == "__main__":
    main()
