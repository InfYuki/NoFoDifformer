"""Compare parallel graph branches on fresh Actor splits with matched learning-rate budgets."""
import argparse
import hashlib
from scripts.screen_nofo_multiscale import inputs
import math
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from ablations.protocol import ROOT, accuracy, get_split, seed_all, sha256
from models.nofo_actor_parallel import CANDIDATES as PARALLEL, build_candidate as parallel_model
from models.nofo_latent import build_candidate as latent_model
from scripts.train_nofo_candidates import model_for, read, write
from scripts.screen_nofo_latent import protocol as historical_protocol
from scripts.tune_nofo_targeted import immutable
from scripts.verify_nofo_confirmation import archive_predictions

DEV = [1201, 1202, 1203]
CONFIRM = list(range(1301, 1311))
RATES = (.003, .005, .0075, .01)
FAMILIES = ("original", "grok", "latent64", *PARALLEL)


def protocol(archive):
    meta = historical_protocol("actor", archive)
    candidates = {}
    for arm in FAMILIES:
        method = "grok" if arm == "grok" else "nofo"
        base = meta["history"][method]["config"]
        candidates[arm] = [dict(trial=i, arm=arm, config=dict(base, lr=rate)) for i, rate in enumerate(RATES)]
    meta.update(dev_seeds=DEV, confirm_seeds=CONFIRM, architectures=list(FAMILIES), candidates=candidates,
                learning_rates=list(RATES))
    for path in ("scripts/screen_actor_parallel.py", "models/nofo_actor_parallel.py"):
        meta["source_sha256"][path] = sha256(ROOT / path)
    return meta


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
    if arm in PARALLEL:
        net = parallel_model(arm, cfg, *dims)
    elif arm == "latent64":
        net = latent_model(arm, cfg, *dims)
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
    primary = max(PARALLEL, key=lambda arm: (winners[arm]["val_accuracy"], -winners[arm]["val_loss"],
                                             -PARALLEL.index(arm)))
    return dict(selected=winners, primary=primary, scores=scores, protocol_sha256=sha256(folder / "protocol.json"))


def report(folder, frozen):
    from scripts.report_nofo_optimization import holm, link, paired_stats, row, table

    out = folder / "report.md"
    if read(folder / "confirmation_lock.json") != {"frozen_sha256": sha256(folder / "frozen.json")}:
        raise ValueError("Confirmation frozen-file hash mismatch")
    lines = ["# Actor 并行分支模型的配对筛选", "",
             "原版 NoFo、GrokFormer、latent64、parallel32 和 parallel64 各比较四档绝对学习率。"
             "每种架构使用开发种子 1201–1203。比较验证准确率均值，平局时取交叉熵较低者，再取编号较小者。"
             "两种并行宽度均进入确认。主要比较使用开发阶段预选的 " + frozen["primary"] +
             "，与三个基线使用相同的十个新划分（1301–1310）。", "",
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
    lines.extend(["", "## 预选并行架构相对基线的配对差", "",
                  "差值单位为百分点，区间为逐项双侧 95% 配对 t 区间，三项检验作 Holm 校正。同图划分可能共享节点。"])
    table(lines, ["基线", "平均差", "95% 区间", "双侧 p", "Holm p"])
    stats = {f: paired_stats([a-b for a,b in zip(results[frozen["primary"]], results[f])]) for f in ("original", "grok", "latent64")}
    adjusted = holm({f: v[3] for f,v in stats.items()})
    for f,(avg,lo,hi,p) in stats.items():
        row(lines, f, "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo, hi), "%.5g" % p, "%.5g" % adjusted[f])
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/actor_parallel")
    p.add_argument("--stage", choices=("dev", "confirm", "report"), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    folder = args.output / "actor"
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
            graph = inputs("actor", args.device, args.archive)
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
            graph = inputs("actor", args.device, args.archive)
            for f in FAMILIES:
                spec = frozen["selected"][f]
                for seed in CONFIRM:
                    fit(folder / "confirm" / f / str(seed), "confirm", spec["arm"], spec["config"], seed, *graph)


if __name__ == "__main__":
    main()
