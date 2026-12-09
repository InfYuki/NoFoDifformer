"""Compare a fixed first restart and a three-restart probability ensemble on Photo."""
import argparse
import hashlib
import math
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from ablations.protocol import ROOT, accuracy, get_split, seed_all, sha256
from models.nofo_headwise import build_candidate
from scripts.screen_photo_filter_input import filtered_inputs, freeze
from scripts.train_nofo_candidates import model_for, read, write
from scripts.tune_nofo_targeted import immutable
from scripts.verify_nofo_confirmation import archive_predictions

SEEDS = tuple(range(3201, 3211))
ARMS = ("headwise", "grok")
RESTARTS = (0, 1, 2)


def protocol(anchor, archive):
    source = anchor / "photo"
    original = read(source / "protocol.json")
    frozen = read(source / "frozen.json")
    if original["dataset"] != "photo" or frozen != freeze(source, original):
        raise ValueError("Photo selection does not match development results")
    upstream = sha256(archive / "upstream/model.py")
    data = sha256(ROOT / "data/photo.pt")
    if upstream != original["official_sha256"] or data != original["data_sha256"]:
        raise ValueError("Source or data differs from the frozen Photo protocol")
    hashes = {path: sha256(ROOT / path) for path in original["source_sha256"]}
    if hashes != original["source_sha256"]:
        raise ValueError("Source files differ from the frozen Photo protocol")
    hashes["scripts/screen_photo_ensemble.py"] = sha256(Path(__file__))
    return dict(dataset="photo", config={a: frozen["selected"][a]["config"] for a in ARMS},
                strengths={a: frozen["selected"][a]["strength"] for a in ARMS},
                split_seeds=list(SEEDS), restarts=list(RESTARTS), init_seed="10 * split_seed + restart",
                single_restart=0, weights=[1/3]*3, frozen_sha256=sha256(source / "frozen.json"),
                data_sha256=data, official_sha256=upstream, source_sha256=hashes, torch_version=str(torch.__version__))


def fit_restart(folder, arm, cfg, seed, restart, split, strength, graph, labels_cpu, y, grok):
    folder.mkdir(parents=True, exist_ok=True)
    init_seed = 10 * seed + restart
    hashes = [hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in split]
    identity = dict(arm=arm, config=cfg, strength=strength, split_seed=seed, restart=restart, init_seed=init_seed, split_hashes=hashes)
    result = folder / "result.json"
    checkpoint = folder / "best.pt"
    cache = folder / "probabilities.npz"
    if result.exists():
        r = read(result)
        if (any(r[k] != v for k, v in identity.items()) or r["checkpoint_sha256"] != sha256(checkpoint)
                or r["probabilities_sha256"] != sha256(cache)):
            raise ValueError("Restart cache mismatch: %s" % folder)
        return
    seed_all(init_seed)
    dims = (int(labels_cpu.max()) + 1, graph[2].size(1), y.device)
    net = build_candidate(arm, cfg, *dims) if arm == "headwise" else model_for(arm, cfg, *dims, grok)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va = [i.to(y.device) for i in split[:2]]
    best, min_ce, stale = -1., float("inf"), 0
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
        if ce < min_ce:
            min_ce, stale = ce, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        logits = net(*graph)
        if not torch.isfinite(logits).all() or accuracy(logits[va], y[va]) != best:
            raise ValueError("Validation checkpoint replay mismatch: %s" % folder)
        probs = logits.double().softmax(-1).cpu().numpy()
    temp = folder / ("best.%d.tmp" % os.getpid())
    torch.save(state, temp)
    temp.replace(checkpoint)
    archive_predictions(cache, {"probabilities": probs})
    write(result, dict(identity, epochs=step, epoch=epoch, val_accuracy=best, val_loss=selected_ce,
                       parameters=sum(p.numel() for p in net.parameters()), checkpoint_sha256=sha256(checkpoint),
                       probabilities_sha256=sha256(cache)))
    print(seed, arm, restart, best, flush=True)


def metrics(probabilities, labels):
    assigned = probabilities[np.arange(len(labels)), labels]
    return dict(accuracy=float(np.mean(probabilities.argmax(1) == labels)),
                nll=float(-np.log(np.maximum(assigned, np.finfo(np.float64).tiny)).mean()))


def summarize(folder, seed, cfgs, strengths):
    with np.load(folder / "split.npz", allow_pickle=False) as arr:
        labels = arr["labels"]
        splits = {k: arr[k] for k in ("train", "val", "test")}
    hashes = [hashlib.sha256(i.tobytes()).hexdigest() for i in splits.values()]
    rows = {}
    for arm in ARMS:
        probs = []
        for restart in RESTARTS:
            run = folder / arm / str(restart)
            r = read(run / "result.json")
            if ((r["arm"], r["split_seed"], r["restart"], r["init_seed"], r["config"], r["strength"], r["split_hashes"])
                    != (arm, seed, restart, 10*seed+restart, cfgs[arm], strengths[arm], hashes)
                    or r["probabilities_sha256"] != sha256(run / "probabilities.npz")):
                raise ValueError(run)
            with np.load(run / "probabilities.npz", allow_pickle=False) as saved:
                p = saved["probabilities"]
            if (p.shape != (len(labels), int(labels.max()) + 1) or not np.isfinite(p).all()
                    or np.any(p < 0) or not np.allclose(p.sum(1), 1., rtol=0, atol=1e-10)):
                raise ValueError("Invalid probability array at %s" % run)
            val = splits["val"]
            if abs(metrics(p[val], labels[val])["accuracy"] - r["val_accuracy"]) > 1e-7:
                raise ValueError("Validation accuracy mismatch at %s" % run)
            probs.append(p)
        for mode, p in (("single", probs[0]), ("ensemble", np.mean(probs, axis=0))):
            rows[arm + "_" + mode] = {k: metrics(p[i], labels[i]) for k, i in splits.items() if k != "train"}
    return dict(split_seed=seed, split_sha256=sha256(folder / "split.npz"), results=rows)


def report(root):
    from scripts.report_nofo_optimization import paired_stats, holm, row, table, link
    out = root / "report.md"
    meta = read(root / "protocol.json")
    rows = []
    for seed in SEEDS:
        d = root / str(seed)
        current = summarize(d, seed, meta["config"], meta["strengths"])
        saved = read(d / "summary.json")
        for name, portions in current["results"].items():
            for part, metrics in portions.items():
                old = saved["results"][name][part]
                if abs(metrics["nll"] - old["nll"]) <= 1e-12:
                    old["nll"] = metrics["nll"]
        if current != saved:
            raise ValueError(d)
        rows.append(current["results"])
    lines = ["# Photo 三次初始化的概率集成", "",
             "headwise 和 GrokFormer 使用 Photo 输入低频混合实验中已冻结的配置和混合强度。在十个新划分上，各训练三次；按验证准确率选检查点，"
             "用第一次初始化作为固定单模型，对三个检查点的类别概率取等权算术平均。模型、成员和权重均在读取测试成绩前确定。",
             "", link("冻结配置、源码与初始化种子规则", root / "protocol.json", out), "", "## 测试成绩", ""]
    table(lines, ["方法", "准确率 %（均值 ± 样本标准差）", "平均负对数似然"])
    for key in rows[0]:
        scores = [100*r[key]["test"]["accuracy"] for r in rows]
        row(lines, key, "%.3f ± %.3f" % (mean(scores), stdev(scores)), "%.5f" % mean(r[key]["test"]["nll"] for r in rows))
    pairs = [(a+"_ensemble",a+"_single") for a in ARMS] + [("headwise_ensemble","grok_ensemble"),
                                                           ("headwise_single","grok_single")]
    stats = {pair: paired_stats([100*(r[pair[0]]["test"]["accuracy"]-r[pair[1]]["test"]["accuracy"])
                                 for r in rows]) for pair in pairs}
    adj = holm({pair:v[3] for pair,v in stats.items()})
    lines.extend(["", "## 配对差", "", "每项报告十个划分上的平均准确率差（百分点）及逐项双侧 95% 配对 t 区间，四项检验作 Holm 校正。"])
    table(lines, ["比较", "平均差", "95% 区间", "双侧 p", "Holm p"])
    for pair,(avg,lo,hi,p) in stats.items():
        row(lines, " − ".join(pair), "%+.3f" % avg, "[%+.3f, %+.3f]" % (lo,hi), "%.5g" % p, "%.5g" % adj[pair])
    lines.extend(["", "## 逐划分测试准确率（%）", ""])
    table(lines, ["划分", *rows[0]])
    for seed, r in zip(SEEDS, rows):
        row(lines, link(str(seed), root / str(seed) / "summary.json", out), *("%.3f" % (100*v["test"]["accuracy"]) for v in r.values()))
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("confirm","report"), required=True)
    p.add_argument("--anchor", type=Path, default=ROOT / "runs/photo_filter_input")
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--output", type=Path, default=ROOT / "runs/photo_ensemble")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    root = args.output / "photo"
    if args.stage == "report":
        report(root)
        return
    from scripts.tune_nofo_joint import writer_lock
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        meta = protocol(args.anchor, args.archive)
        immutable(root / "protocol.json", meta)
        graphs = filtered_inputs(args.device, args.archive)
        _, labels_cpu, _, _ = graphs[0.0]
        for seed in args.seeds or SEEDS:
            folder = root / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            split = get_split(labels_cpu, int(labels_cpu.max()) + 1, seed)
            arrays = dict(zip(("train", "val", "test"), [i.numpy() for i in split]))
            arrays["labels"] = labels_cpu.numpy()
            if (folder / "split.npz").exists():
                with np.load(folder / "split.npz", allow_pickle=False) as saved:
                    if any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                        raise ValueError("Split cache mismatch: %s" % folder)
            else:
                archive_predictions(folder / "split.npz", arrays)
            for arm in ARMS:
                for restart in RESTARTS:
                    fit_restart(folder / arm / str(restart), arm, meta["config"][arm], seed, restart,
                                split, meta["strengths"][arm], *graphs[meta["strengths"][arm]])
            immutable(folder / "summary.json", summarize(folder, seed, meta["config"], meta["strengths"]))


if __name__ == "__main__":
    main()
