"""Actor input-dropout comparison on new proportionally stratified node splits."""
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
from models.nofo_latent import build_candidate
from scripts.screen_actor_ensemble import protocol as frozen_protocol
from scripts.train_nofo_candidates import model_for, read, write
from scripts.tune_nofo_targeted import immutable
from scripts.verify_nofo_confirmation import archive_predictions

DEV = (1601, 1602, 1603)
CONFIRM = tuple(range(1701, 1711))
INPUT_DROPOUT = {"input30": .30, "input10": .10}
ARMS = (*INPUT_DROPOUT, "grok")


def stratified_split(labels, seed):
    gen = torch.Generator().manual_seed(seed)
    groups = [[], [], []]
    for c in range(int(labels.max()) + 1):
        idx = torch.nonzero(labels == c, as_tuple=False).flatten()
        idx = idx[torch.randperm(len(idx), generator=gen)]
        ntrain, nval = int(round(.6 * len(idx))), int(round(.2 * len(idx)))
        parts = (idx[:ntrain], idx[ntrain:ntrain+nval], idx[ntrain+nval:])
        if any(len(part) == 0 for part in parts):
            raise ValueError("Class too small for three nonempty proportional splits")
        for group, part in zip(groups, parts):
            group.append(part)
    return tuple(torch.cat(group) for group in groups)


def protocol(parallel, archive):
    source = frozen_protocol(parallel, archive)
    cfg = source["config"]
    hashes = dict(source["source_sha256"])
    hashes["scripts/screen_actor_input_dropout.py"] = sha256(Path(__file__))
    return dict(dataset="actor", dev_seeds=list(DEV), confirm_seeds=list(CONFIRM), input_dropout=INPUT_DROPOUT,
                config={a: cfg["grok" if a == "grok" else "latent64"] for a in ARMS}, source_sha256=hashes,
                frozen_sha256=source["frozen_sha256"], official_sha256=source["official_sha256"],
                data_sha256=source["data_sha256"], torch_version=source["torch_version"],
                split="independent per-class permutation; round(0.6*n), round(0.2*n), remainder")


def fit(folder, stage, arm, cfg, seed, graph, labels_cpu, y, grok):
    split = stratified_split(labels_cpu, seed)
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
    if arm in INPUT_DROPOUT:
        net = build_candidate("latent64", cfg, *dims)
        net.feat_dp1.p = INPUT_DROPOUT[arm]
        if net.feat_dp2.p != cfg["feat_dropout"]:
            raise ValueError("Unexpected hidden dropout")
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
                  input_dropout=INPUT_DROPOUT.get(arm), hidden_dropout=cfg["feat_dropout"],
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
    values, paired = {}, {}
    for arm in ARMS:
        rows = []
        for seed in DEV:
            path = folder / "dev" / arm / str(seed) / "result.json"
            r = read(path)
            if (r["stage"] != "dev" or r["seed"] != seed or r["arm"] != arm or r["config"] != meta["config"][arm]
                    or "test_accuracy" in r or paired.setdefault(seed, r["split_hashes"]) != r["split_hashes"]):
                raise ValueError(path)
            rows.append(r)
        values[arm] = dict(val_accuracy=mean(r["val_accuracy"] for r in rows), val_loss=mean(r["val_loss"] for r in rows))
    return dict(dev=values, confirm_arms=list(ARMS), protocol_sha256=sha256(folder / "protocol.json"))


def report(folder, meta, frozen):
    from scripts.report_nofo_optimization import paired_stats, holm, row, table
    values, supports = {}, {}
    for seed in CONFIRM:
        shared, shared_labels = None, None
        for arm in ARMS:
            path = folder / "confirm" / arm / str(seed)
            r = read(path / "result.json")
            if (r["stage"] != "confirm" or r["seed"] != seed or r["arm"] != arm or r["config"] != meta["config"][arm]
                    or r["input_dropout"] != INPUT_DROPOUT.get(arm) or r["hidden_dropout"] != meta["config"][arm]["feat_dropout"]
                    or r["predictions_sha256"] != sha256(path / "predictions.npz")):
                raise ValueError(path)
            with np.load(path / "predictions.npz", allow_pickle=False) as saved:
                y, pred = saved["labels"], saved["predictions"]
                expected = stratified_split(torch.from_numpy(y), seed)
                if shared_labels is not None and not np.array_equal(shared_labels, y):
                    raise ValueError(path)
                shared_labels = y
                counts = {}
                for i, part in enumerate(("train", "val", "test")):
                    ix = saved[part]
                    if (not np.array_equal(expected[i].numpy(), ix) or hashlib.sha256(ix.tobytes()).hexdigest() != r["split_hashes"][i]):
                        raise ValueError(path)
                    counts[part] = np.bincount(y[ix], minlength=int(y.max())+1).tolist()
                    if part != "train" and abs(np.mean(y[ix] == pred[ix]) - r[part+"_accuracy"]) > 1e-7:
                        raise ValueError(path)
                if shared is not None and r["split_hashes"] != shared:
                    raise ValueError(path)
                shared = r["split_hashes"]
                t = saved["test"]
                recalls = [float(np.mean(pred[t][y[t]==c] == c)) for c in range(len(counts["test"]))]
                supports[seed] = counts
                values[seed,arm] = dict(accuracy=r["test_accuracy"], balanced=mean(recalls), recalls=recalls)
    lines = ["# Actor 输入 dropout 配对实验", "",
             "latent64 的输入编码分支和原始特征直连都调用 feat_dp1，比较同一模块的 p=0.30 与 p=0.10。"
             "两组的隐藏层 feat_dp2 均为 p=%.2f。GrokFormer 沿用冻结配置。"
             "每类独立打乱，训练、验证分别取四舍五入后的 60%%、20%%，余下节点用于测试。"
             "开发用 1601–1603，三个条件全部进入 1701–1710 的确认。检查点按验证准确率选择。"
             % meta["config"]["input30"]["feat_dropout"], "", "## 开发与确认", ""]
    table(lines, ["组", "开发平均验证 %", "确认准确率 %（均值 ± 标准差）", "均衡准确率 %（均值 ± 标准差）"])
    for arm in ARMS:
        scores = [[100*values[s,arm][metric] for s in CONFIRM] for metric in ("accuracy","balanced")]
        row(lines, arm, "%.3f" % (100*frozen["dev"][arm]["val_accuracy"]),
            *("%.3f ± %.3f" % (mean(v),stdev(v)) for v in scores))
    lines.extend(["", "## 类别覆盖与测试召回率", "", "各确认种子共享相同的逐类份额，具体节点随种子变化。均衡准确率为所有类别召回率的算术平均。"])
    counts = supports[CONFIRM[0]]
    if any(v != counts for v in supports.values()):
        raise ValueError("Inconsistent per-class support")
    table(lines, ["类别", "训练数", "验证数", "测试数", *(a+" 召回 %" for a in ARMS)])
    for c in range(len(counts["test"])):
        row(lines,c,*(counts[p][c] for p in ("train","val","test")),
            *("%.3f" % (100*mean(values[s,a]["recalls"][c] for s in CONFIRM)) for a in ARMS))
    lines.extend(["", "## 配对差（百分点）", "",
                  "按种子计算双侧配对 t 区间，每项指标的三个架构对比分别作 Holm 校正。"])
    table(lines, ["指标","比较","平均差","95% 区间","双侧 p","Holm p"])
    for metric in ("accuracy","balanced"):
        pairs = (("input10","input30"),("input10","grok"),("input30","grok"))
        stats = {p:paired_stats([100*(values[s,p[0]][metric]-values[s,p[1]][metric]) for s in CONFIRM]) for p in pairs}
        adj = holm({p:v[3] for p,v in stats.items()})
        for p,(avg,lo,hi,pv) in stats.items():
            row(lines,metric," − ".join(p),"%+.3f"%avg,"[%+.3f, %+.3f]"%(lo,hi),"%.4g"%pv,"%.4g"%adj[p])
    lines.extend(["","## 逐划分确认（准确率 / 均衡准确率，%）",""])
    table(lines, ["种子",*ARMS])
    for seed in CONFIRM:
        row(lines,seed,*("%.3f / %.3f"%(100*values[seed,a]["accuracy"],100*values[seed,a]["balanced"]) for a in ARMS))
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parallel",type=Path,default=ROOT/"runs/actor_parallel")
    p.add_argument("--archive",type=Path,default=ROOT/"grokformer_reproduction")
    p.add_argument("--output",type=Path,default=ROOT/"runs/actor_input_dropout")
    p.add_argument("--stage",required=True,choices=("dev","confirm","report"))
    p.add_argument("--device",default="cuda:0")
    args = p.parse_args()
    folder = args.output / "actor"
    if args.stage == "report":
        meta = read(folder / "protocol.json")
        frozen = freeze(folder, meta)
        if frozen != read(folder / "frozen.json"):
            raise ValueError("Development archive mismatch")
        report(folder, meta, frozen)
        return
    from scripts.tune_nofo_joint import writer_lock
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder):
        meta = protocol(args.parallel,args.archive)
        immutable(folder/"protocol.json",meta)
        if args.stage == "confirm" and freeze(folder,meta) != read(folder/"frozen.json"):
            raise ValueError("Development archive mismatch")
        graph = inputs("actor",args.device,args.archive)
        for seed in DEV if args.stage=="dev" else CONFIRM:
            for arm in ARMS:
                fit(folder/args.stage/arm/str(seed),args.stage,arm,meta["config"][arm],seed,*graph)
        if args.stage=="dev":
            immutable(folder/"frozen.json",freeze(folder,meta))


if __name__=="__main__":
    main()
