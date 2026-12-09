"""Screen two multiscale architectures on three fresh validation splits per graph."""
import argparse
import hashlib
import importlib.util
import math
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from ablations.protocol import ROOT, accuracy, get_split, seed_all, sha256
from models.nofo_multiscale import CANDIDATES, build_candidate
from scripts.train_nofo_candidates import historical, model_for, read, write
from scripts.tune_nofo_targeted import immutable
from scripts.verify_nofo_confirmation import archive_predictions

DATASETS = ("actor", "pubmed", "texas")
DEV = [601, 602, 603]
CONFIRM = list(range(701, 711))
ARMS = ("original",) + tuple(CANDIDATES)


def protocol(ds, archive):
    history = historical(archive, ds)
    return dict(dataset=ds, dev_seeds=DEV, confirm_seeds=CONFIRM, architectures=list(ARMS),
                history=history, data_sha256=sha256(ROOT / "data" / (ds + ".pt")),
                official_sha256=sha256(archive / "upstream/model.py"), torch_version=str(torch.__version__),
                historical_sha256={str(i): sha256(archive / "matched" / ds / ("%02d.selection.json" % i))
                                   for i in range(1, 11)},
                source_sha256={p: sha256(ROOT / p) for p in (
                    "scripts/screen_nofo_multiscale.py", "models/nofo_multiscale.py", "models/nofo_experimental.py",
                    "models/model_DTGFKAN.py", "scripts/train_nofo_candidates.py", "ablations/models.py",
                    "ablations/protocol.py", "scripts/verify_nofo_confirmation.py", "scripts/tune_nofo_targeted.py")})


def inputs(ds, device, archive):
    module = importlib.util.spec_from_file_location("official_grok", str(archive / "upstream/model.py"))
    official = importlib.util.module_from_spec(module)
    module.loader.exec_module(official)
    e, u, x, y = torch.load(ROOT / "data" / (ds + ".pt"), map_location="cpu")
    labels = y.argmax(1) if y.ndim > 1 and y.size(1) > 1 else y.reshape(-1)
    return tuple(t.to(device) for t in (e, u, x)), labels, labels.to(device), official.GrokFormer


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
    net = build_candidate(arm, cfg, *dims) if arm in CANDIDATES else model_for(arm, cfg, *dims, grok)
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


def freeze(folder):
    scores = {}
    shared = {}
    config = read(folder / "protocol.json")["history"]["nofo"]["config"]
    for arm in ARMS:
        rows = [read(folder / "dev" / arm / str(seed) / "result.json") for seed in DEV]
        for seed, r in zip(DEV, rows):
            if (r["seed"] != seed or r["arm"] != arm or r["config"] != config or r["stage"] != "dev" or "test_accuracy" in r
                    or shared.setdefault(seed, r["split_hashes"]) != r["split_hashes"]):
                raise ValueError(folder)
        scores[arm] = dict(val_accuracy=mean(r["val_accuracy"] for r in rows),
                           val_loss=mean(r["val_loss"] for r in rows))
    selected = max(CANDIDATES, key=lambda arm: (scores[arm]["val_accuracy"], -scores[arm]["val_loss"],
                                                -CANDIDATES.index(arm)))
    return dict(selected=selected, scores=scores, protocol_sha256=sha256(folder / "protocol.json"))


def locks(root):
    result = {}
    for ds in DATASETS:
        folder = root / ds
        if read(folder / "frozen.json") != freeze(folder):
            raise ValueError("Development selection mismatch: %s" % ds)
        result[ds] = sha256(folder / "frozen.json")
    return result


def report(root):
    from scripts.report_nofo_optimization import holm, link, paired_stats, row, table

    output = root / "report.md"
    locked = locks(root)
    lines = ["# 三图多尺度架构筛选", "",
             "每图从历史八个候选中，分别为 NoFo 和 GrokFormer 选取十个既有划分平均验证准确率最高的配置。"
             "开发种子 601–603 上，原版 NoFo 与两种新架构使用同一训练配置。两种新架构中按平均验证准确率、"
             "较低验证交叉熵、预设顺序选出一个，即使两者开发均值均低于原版也进入确认。"
             "三图全部冻结后，使用种子 701–710 比较新架构、原版和 GrokFormer。", "", "## 开发验证准确率", ""]
    table(lines, ["数据集", *ARMS, "入选架构", "入选 − 原版（百分点）"])
    confirm, details, stats = [], [], {}
    table(confirm, ["数据集", "原版 NoFo %", "选定新架构 %", "GrokFormer %"])
    for ds in DATASETS:
        folder = root / ds
        f = read(folder / "frozen.json")
        meta = read(folder / "protocol.json")
        if read(folder / "global_freeze.json") != locked:
            raise ValueError(folder)
        winner = f["selected"]
        scores = {k: 100 * v["val_accuracy"] for k, v in f["scores"].items()}
        row(lines, ds, *("%.2f" % scores[k] for k in ARMS), winner, "%+.2f" % (scores[winner] - scores["original"]))
        details.extend(["", "### " + ds, "", link("冻结记录", folder / "frozen.json", output)
                        + " · " + link("模型配置与来源", folder / "protocol.json", output)])
        shared, values = {}, {}
        for arm in ("original", winner, "grok"):
            values[arm] = []
            cfg = meta["history"]["grok" if arm == "grok" else "nofo"]["config"]
            for seed in CONFIRM:
                run = folder / "confirm" / arm / str(seed)
                r = read(run / "result.json")
                if (r["seed"] != seed or r["stage"] != "confirm" or r["arm"] != arm or r["config"] != cfg
                        or shared.setdefault(seed, r["split_hashes"]) != r["split_hashes"]
                        or sha256(run / "predictions.npz") != r["predictions_sha256"]):
                    raise ValueError(run)
                with np.load(run / "predictions.npz", allow_pickle=False) as arr:
                    for i, part in enumerate(("train", "val", "test")):
                        ix = arr[part]
                        if hashlib.sha256(ix.tobytes()).hexdigest() != r["split_hashes"][i]:
                            raise ValueError(run)
                        if part != "train" and abs((arr["predictions"][ix] == arr["labels"][ix]).mean()
                                                   - r[part + "_accuracy"]) > 1e-7:
                            raise ValueError(run)
                values[arm].append(100 * r["test_accuracy"])
        order = ("original", winner, "grok")
        row(confirm, ds, *("%.2f ± %.2f" % (mean(values[a]), stdev(values[a])) for a in order))
        for base in ("original", "grok"):
            stats[ds, base] = paired_stats([x-y for x, y in zip(values[winner], values[base])])
        table(details, ["种子", *order])
        for i, seed in enumerate(CONFIRM):
            row(details, seed, *(link("%.2f" % values[a][i], folder / "confirm" / a / str(seed) / "result.json",
                                      output) for a in order))
    lines.extend(["", "## 确认测试准确率", "", "表中为十次确认的均值 ± 样本标准差。"] + confirm +
                 ["", "## 新架构的配对差值", "", "差值单位为百分点，每项对比跨三图做 Holm 校正。"
                  "逐项 95% 区间使用配对 t 分布；同一图的随机划分可能重叠。"])
    table(lines, ["数据集", "对照", "平均差", "95% 区间", "双侧 p", "Holm p"])
    for base in ("original", "grok"):
        adjusted = holm({ds: stats[ds, base][3] for ds in DATASETS})
        for ds in DATASETS:
            avg, lo, hi, p = stats[ds, base]
            row(lines, ds, base, "%+.2f" % avg, "[%+.2f, %+.2f]" % (lo, hi), "%.4g" % p, "%.4g" % adjusted[ds])
    output.write_text("\n".join(lines + details) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--stage", required=True, choices=("dev", "confirm", "report"))
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/nofo_multiscale")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.stage == "report":
        report(args.output)
        return
    from scripts.tune_nofo_joint import writer_lock
    global_locks = locks(args.output) if args.stage == "confirm" else None
    for ds in ([args.dataset] if args.dataset else DATASETS):
        folder = args.output / ds
        folder.mkdir(parents=True, exist_ok=True)
        with writer_lock(folder):
            meta = protocol(ds, args.archive)
            immutable(folder / "protocol.json", meta)
            if args.stage == "confirm":
                immutable(folder / "global_freeze.json", global_locks)
                selected = read(folder / "frozen.json")["selected"]
                arms, seeds = ("original", selected, "grok"), CONFIRM
            else:
                arms, seeds = ARMS, DEV
            graph = inputs(ds, args.device, args.archive)
            for arm in arms:
                cfg = meta["history"]["grok" if arm == "grok" else "nofo"]["config"]
                for seed in seeds:
                    fit(folder / args.stage / arm / str(seed), args.stage, arm, cfg, seed, *graph)
            del graph
            if args.stage == "dev":
                immutable(folder / "frozen.json", freeze(folder))


if __name__ == "__main__":
    main()
