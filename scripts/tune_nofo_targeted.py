"""Targeted equal-budget follow-up from joint-search locks, with fresh paired splits."""
import argparse
import ast
import hashlib
import json
import math
import os
import shlex
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from ablations.protocol import ROOT, accuracy, seed_all, sha256
from models.nofo_accuracy import CANDIDATES, build_candidate, candidate_optimizer_groups
from models.nofo_experimental import optimizer_groups
from scripts.train_nofo_candidates import model_for, read, write
from scripts.verify_nofo_confirmation import archive_predictions

DATASETS = ("actor", "pubmed", "texas")
FAMILIES = ("modified", "grok")
DEV = [401, 402, 403]
CONFIRM = list(range(501, 511))
ROLES = ("original_anchor", "modified_anchor", "modified_winner", "grok_anchor", "grok_winner")
ROLE_LABELS = ("原版固定", "改版锚点", "改版追加胜者", "Grok 锚点", "Grok 追加胜者")


def immutable(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("Incompatible prior experiment at %s" % path)
    else:
        write(path, data)


def nearest(value, options):
    return min((v for v in options if v != value), key=lambda v: (abs(v - value), v))


def effective_key(arm, cfg):
    params = cfg.copy()
    if arm != "grok":
        params.pop("weight_penalty", None)
        if params.get("num_freq") is not None and params.get("norm") == "none":
            params.pop("dim", None)
    return arm, tuple(sorted(params.items()))


def add_manual(specs, dataset, family, anchor):
    module = "train_org" if family == "grok" else "train"
    script = ROOT / "scripts" / (module + ".py")
    defaults = {}
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument" and node.args:
            key = ast.literal_eval(node.args[0]).lstrip("-")
            if key in anchor["config"]:
                defaults[key] = ast.literal_eval(next(kw.value for kw in node.keywords if kw.arg == "default"))
    templates = {}
    for lineno, line in enumerate((ROOT / "scripts/run.sh").read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.lstrip().startswith("python "):
            continue
        tokens = shlex.split(line, comments=True)
        if tokens[:3] != ["python", "-m", "scripts." + module]:
            continue
        fields = dict(zip(tokens[3::2], tokens[4::2]))
        if fields.get("--dataset") != dataset:
            continue
        cfg = anchor["config"].copy()
        for key, default in defaults.items():
            if key not in ("epoch", "patience"):
                cfg[key] = type(default)(fields["--" + key]) if "--" + key in fields else default
        signature = effective_key(anchor["arm"], cfg)
        template = templates.setdefault(signature, dict(config=cfg, source_lines=[], explicit=len(fields)))
        template["source_lines"].append(lineno)
    seen = {effective_key(s["arm"], s["config"]) for s in specs}
    # Prefer distinct unaltered manual settings, then local learning-rate variants.
    for scale in (1., .5, .75, 1.25, 1.5, 2.):
        for t in sorted(templates.values(), key=lambda t: (-t["explicit"], t["source_lines"][0])):
            cfg = dict(t["config"], lr=t["config"]["lr"] * scale)
            key = effective_key(anchor["arm"], cfg)
            if key in seen:
                continue
            seen.add(key)
            specs.append(dict(trial=len(specs), change="run.sh", lr_scale=scale, arm=anchor["arm"],
                              config=cfg, source_module="scripts." + module, source_lines=t["source_lines"]))
            if len(specs) == 10:
                return
    raise ValueError("Insufficient distinct manual configurations for %s/%s" % (dataset, family))


def protocol(joint, dataset, archive):
    anchors, locks, spaces = {}, {}, {}
    for family in ("original", "modified", "grok"):
        source = joint / dataset / family
        meta = read(source / "protocol.json")
        frozen = read(source / "frozen.json")
        if (meta["dataset"] != dataset or meta["family"] != family or
                frozen["protocol_sha256"] != sha256(source / "protocol.json")):
            raise ValueError("Incompatible joint-search lock at %s" % source)
        summaries = [read(source / "trials" / ("%03d" % i) / "summary.json")
                     for i in range(meta["trials"])]
        winner = max(summaries, key=lambda r: (r["val_accuracy"], -r["val_loss"], -r["trial"]))
        if any(frozen[k] != winner[k] for k in winner):
            raise ValueError("Joint-search selection differs from development records: %s" % source)
        anchors[family] = dict(arm=frozen["arm"], config=frozen["config"])
        locks[family] = sha256(source / "frozen.json")
        spaces[family] = meta["search_space"]
    candidates = {}
    for family in FAMILIES:
        anchor = anchors[family]
        settings = [("anchor", anchor)]
        if family == "modified":
            settings.extend((name, dict(arm=name, config=anchor["config"])) for name in CANDIDATES)
        else:
            for key in ("k", "nlayer", "feat_dropout"):
                cfg = anchor["config"].copy()
                cfg[key] = nearest(cfg[key], spaces[family][key])
                settings.append((key, dict(arm="grok", config=cfg)))
        specs = []
        for name, choice in settings:
            for multiplier in (1., .5):
                cfg = dict(choice["config"], lr=choice["config"]["lr"] * multiplier)
                specs.append(dict(trial=len(specs), change=name, lr_scale=multiplier, arm=choice["arm"], config=cfg))
        if len({json.dumps([s["arm"], s["config"]], sort_keys=True) for s in specs}) != 8:
            raise ValueError("Expected eight distinct candidates per family")
        add_manual(specs, dataset, family, anchor)
        candidates[family] = specs
    tracked = ["scripts/tune_nofo_targeted.py", "scripts/train_nofo_candidates.py", "scripts/tune_nofo_joint.py",
               "models/nofo_accuracy.py", "models/model_DTGFKAN.py", "models/nofo_experimental.py",
               "ablations/models.py", "ablations/protocol.py", "scripts/run.sh", "scripts/train.py", "scripts/train_org.py"]
    data_hash = sha256(ROOT / "data" / (dataset + ".pt"))
    official_hash = sha256(archive / "upstream/model.py")
    if meta["data_sha256"] != data_hash or meta["upstream_sha256"] != official_hash:
        raise ValueError("Data or official implementation differs from joint search")
    return dict(dataset=dataset, joint_frozen_sha256=locks, anchors=anchors, candidates=candidates,
                dev_seeds=DEV, confirm_seeds=CONFIRM, data_sha256=data_hash, upstream_sha256=official_hash,
                torch_version=str(torch.__version__), source_sha256={p: sha256(ROOT / p) for p in tracked})


def train(folder, stage, seed, spec, inputs):
    graph, y, splits, grok = inputs
    indices, hashes = splits[seed]
    arm, cfg = spec["arm"], spec["config"]
    identity = dict(stage=stage, seed=seed, arm=arm, config=cfg, split_hashes=hashes)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "result.json"
    if path.exists():
        row = read(path)
        if (any(row[k] != v for k, v in identity.items()) or sha256(folder / "best.pt") != row["checkpoint_sha256"]
                or ("test_accuracy" in row) != (stage == "confirm")):
            raise ValueError("Incompatible result: %s" % path)
        if stage == "confirm" and sha256(folder / "predictions.npz") != row["predictions_sha256"]:
            raise ValueError("Prediction hash mismatch: %s" % path)
        return row
    seed_all(seed)
    dims = (int(y.max()) + 1, graph[2].size(1), y.device)
    if arm in CANDIDATES:
        net = build_candidate(arm, cfg, *dims)
        params = candidate_optimizer_groups(net, arm, cfg["weight_decay"])
    else:
        net = model_for(arm, cfg, *dims, grok)
        params = (net.parameters() if arm == "grok" else
                  optimizer_groups(net, cfg["weight_decay"], no_decay_freq=arm == "freq_no_decay"))
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va, te = indices
    best_acc, best_loss, stale = -1, float("inf"), 0
    for epoch in range(1, cfg["epoch"] + 1):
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
        if acc > best_acc:
            best_acc, selected_ce, selected_epoch = acc, ce, epoch
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ce < best_loss:
            best_loss, stale = ce, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    temp = folder / ("best.%d.tmp" % os.getpid())
    torch.save(best, temp)
    temp.replace(folder / "best.pt")
    record = dict(identity, val_accuracy=best_acc, val_loss=selected_ce, epochs=epoch, epoch=selected_epoch,
                  parameters=sum(p.numel() for p in net.parameters()), checkpoint_sha256=sha256(folder / "best.pt"))
    if stage == "confirm":
        net.load_state_dict(best)
        with torch.no_grad():
            logits = net(*graph)
            if accuracy(logits[va], y[va]) != best_acc:
                raise ValueError("Checkpoint validation replay mismatch at %s" % folder)
            record["test_accuracy"] = accuracy(logits[te], y[te])
            arrays = {}
            for label, subset in zip(("train", "val", "test"), indices):
                arrays[label + "_indices"] = subset.cpu().numpy()
                arrays[label + "_labels"] = y[subset].cpu().numpy()
                arrays[label + "_predictions"] = logits[subset].argmax(-1).cpu().numpy()
            archive_predictions(folder / "predictions.npz", arrays)
            record["predictions_sha256"] = sha256(folder / "predictions.npz")
    write(path, record)
    print(stage, seed, arm, best_acc, record.get("test_accuracy", ""), flush=True)
    return record


def develop(folder, meta, inputs):
    selected = {}
    for family in FAMILIES:
        scores = []
        for spec in meta["candidates"][family]:
            trial = folder / "dev" / family / ("%02d" % spec["trial"])
            runs = [train(trial / str(seed), "dev", seed, spec, inputs) for seed in DEV]
            summary = dict(spec, val_accuracy=mean(r["val_accuracy"] for r in runs),
                           val_loss=mean(r["val_loss"] for r in runs))
            immutable(trial / "summary.json", summary)
            scores.append(summary)
        selected[family] = max(scores, key=lambda s: (s["val_accuracy"], -s["val_loss"], -s["trial"]))
    immutable(folder / "frozen.json", dict(selected=selected, protocol_sha256=sha256(folder / "protocol.json")))


def confirm(folder, meta, inputs, locks):
    immutable(folder / "global_freeze.json", locks)
    locked = read(folder / "frozen.json")["selected"]
    aliases = {}
    for role in ROLES:
        family, kind = role.split("_")
        key = family + ("_00" if kind == "anchor" else "_%02d" % locked[family]["trial"])
        aliases[role] = key
    immutable(folder / "confirmation_roles.json", aliases)
    completed = set()
    for role, key in aliases.items():
        if key in completed:
            continue
        completed.add(key)
        family, kind = role.split("_")
        spec = meta["anchors"][family] if kind == "anchor" else locked[family]
        for seed in CONFIRM:
            train(folder / "confirm" / key / str(seed), "confirm", seed, spec, inputs)


def frozen_hashes(root):
    locks = {}
    for ds in DATASETS:
        folder = root / ds
        if read(folder / "frozen.json")["protocol_sha256"] != sha256(folder / "protocol.json"):
            raise ValueError("Targeted protocol hash mismatch: %s" % ds)
        locks[ds] = sha256(folder / "frozen.json")
    return locks

def report(root, target):
    from scripts.report_nofo_optimization import holm, link, paired_stats, row, table

    lines = ["# Actor、PubMed 与 Texas 的定向补充实验", "",
             "两家各追加 10 个候选，每候选在开发种子 401–403 上训练，共 180 次开发训练。"
             "改版 NoFo 比较联合搜索锚点与三个结构或优化变体，各用原学习率及其一半。"
             "GrokFormer 比较锚点与三个单项邻近配置（阶数、传播层数、特征 dropout），学习率预算相同。"
             "每家最后两个候选取自 scripts/run.sh 中对应数据集的训练命令，保留冻结的轮数与早停耐心。"
             "NoFo 沿用入选改版，将 scripts.train 的手工超参应用于该模型；Grok 使用 scripts.train_org 的手工超参。"
             "如有效配置重复，优先尝试其他手工行，再改变手工学习率。表内手工行的倍率以该行的学习率为基准。"
             "候选按三次验证准确率均值选优，同分取验证交叉熵较低者，再取较小编号。"
             "原版 NoFo 使用主联合搜索冻结参数，未参加本次追加搜索。", "",
             "确认种子为 501–510。每图五个报告角色共享训练、验证与测试划分；追加胜者若就是锚点，两列引用同一训练。"
             "三张图按先前结果选定，结论只覆盖这三张图。", "", "## 确认测试准确率", "",
             "数值为十个配对划分的均值 ± 样本标准差（%）。"]
    table(lines, ["数据集", *ROLE_LABELS])
    details, stats, global_locks = [], {}, frozen_hashes(root)
    comparisons = [(2, 4), (2, 1), (4, 3), (2, 0), (1, 3)]
    for ds in DATASETS:
        folder = root / ds
        meta = read(folder / "protocol.json")
        locked = read(folder / "frozen.json")["selected"]
        aliases = read(folder / "confirmation_roles.json")
        if read(folder / "global_freeze.json") != global_locks:
            raise ValueError("Global lock mismatch: %s" % ds)
        paired = {}
        details.extend(["", "## " + ds, "", "### 开发筛选", "",
                        link("输入锚点、候选参数与源码哈希", folder / "protocol.json", target)])
        table(details, ["模型组", "候选", "变体或变更", "学习率倍数", "401 %", "402 %", "403 %",
                        "平均验证 %", "平均交叉熵", "入选"])
        for family in FAMILIES:
            scores = []
            for spec in meta["candidates"][family]:
                trial = folder / "dev" / family / ("%02d" % spec["trial"])
                values = []
                for seed in DEV:
                    path = trial / str(seed) / "result.json"
                    r = read(path)
                    if (r["stage"] != "dev" or r["seed"] != seed or r["config"] != spec["config"] or
                            r["arm"] != spec["arm"] or "test_accuracy" in r or
                            paired.setdefault(seed, r["split_hashes"]) != r["split_hashes"]):
                        raise ValueError(path)
                    values.append((r, path))
                score = dict(spec, val_accuracy=mean(r["val_accuracy"] for r, _ in values),
                             val_loss=mean(r["val_loss"] for r, _ in values))
                if read(trial / "summary.json") != score:
                    raise ValueError(trial)
                scores.append(score)
                change = spec["change"]
                if "source_lines" in spec:
                    change += " L" + "/".join(map(str, spec["source_lines"]))
                row(details, family, spec["trial"], change, spec["lr_scale"],
                    *(link("%.2f" % (100 * r["val_accuracy"]), path, target) for r, path in values),
                    "%.2f" % (100 * score["val_accuracy"]), "%.5f" % score["val_loss"],
                    "是" if locked[family]["trial"] == spec["trial"] else "")
            if len(scores) != 10 or max(scores, key=lambda s: (s["val_accuracy"], -s["val_loss"], -s["trial"])) != locked[family]:
                raise ValueError("Wrong selection: %s/%s" % (ds, family))
        samples = []
        details.extend(["", "### 冻结参数", ""])
        for role, label in zip(ROLES, ROLE_LABELS):
            family, kind = role.split("_")
            spec = meta["anchors"][family] if kind == "anchor" else locked[family]
            expected = family + ("_00" if kind == "anchor" else "_%02d" % locked[family]["trial"])
            if aliases[role] != expected:
                raise ValueError("Unexpected confirmation role: %s" % role)
            details.append("- %s（%s）　`%s`" % (label, spec["arm"], json.dumps(spec["config"], sort_keys=True)))
            records = []
            for seed in CONFIRM:
                run = folder / "confirm" / expected / str(seed)
                record = read(run / "result.json")
                if (record["stage"] != "confirm" or record["seed"] != seed or record["arm"] != spec["arm"]
                        or record["config"] != spec["config"] or paired.setdefault(seed, record["split_hashes"]) != record["split_hashes"]
                        or sha256(run / "predictions.npz") != record["predictions_sha256"]):
                    raise ValueError(run)
                with np.load(run / "predictions.npz", allow_pickle=False) as prediction:
                    for i, part in enumerate(("train", "val", "test")):
                        idx = prediction[part + "_indices"]
                        if hashlib.sha256(idx.tobytes()).hexdigest() != record["split_hashes"][i]:
                            raise ValueError(run)
                        correct = (prediction[part + "_predictions"] == prediction[part + "_labels"])
                        if len(correct) != len(idx) or (part != "train" and
                                abs(correct.mean() - record[part + "_accuracy"]) > 1e-7):
                            raise ValueError(run)
                records.append(100 * record["test_accuracy"])
            samples.append(records)
        row(lines, ds, *("%.2f ± %.2f" % (mean(v), stdev(v)) for v in samples))
        for a, b in comparisons:
            stats[ds, a, b] = paired_stats([x-y for x, y in zip(samples[a], samples[b])])
        details.extend(["", "### 各确认划分测试准确率", ""])
        table(details, ["种子", *ROLE_LABELS])
        for i, seed in enumerate(CONFIRM):
            row(details, seed, *(link("%.2f" % s[i], folder / "confirm" / aliases[role] / str(seed) / "result.json", target)
                                 for role, s in zip(ROLES, samples)))
    lines.extend(["", "## 配对比较", "",
                  "差值单位为百分点。按同种子差值计算双侧配对 t 区间和 p 值，每项对比跨三张图作 Holm 校正。"
                  "同一图的随机划分可能共享节点。"])
    table(lines, ["数据集", "比较", "均值差", "逐项 95% 区间", "双侧 p", "Holm p"])
    for a, b in comparisons:
        adjusted = holm({ds: stats[ds, a, b][3] for ds in DATASETS})
        for ds in DATASETS:
            avg, lo, hi, p = stats[ds, a, b]
            row(lines, ds, ROLE_LABELS[a] + " − " + ROLE_LABELS[b], "%+.3f" % avg,
                "[%+.3f, %+.3f]" % (lo, hi), "%.4g" % p, "%.4g" % adjusted[ds])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines + details) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("dev", "confirm", "report"), required=True)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--joint", type=Path, default=ROOT / "runs/nofo_joint_optuna")
    p.add_argument("--output", type=Path, default=ROOT / "runs/nofo_targeted")
    p.add_argument("--archive", type=Path, default=ROOT / "grokformer_reproduction")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--report-path", type=Path)
    args = p.parse_args()
    if args.stage == "report":
        report(args.output, args.report_path or args.output / "report.md")
        return
    from scripts.tune_nofo_joint import load_inputs, writer_lock
    datasets = [args.dataset] if args.dataset else DATASETS
    for ds in datasets:
        meta = protocol(args.joint, ds, args.archive)
        folder = args.output / ds
        folder.mkdir(parents=True, exist_ok=True)
        with writer_lock(folder):
            immutable(folder / "protocol.json", meta)
            if args.stage == "dev":
                inputs = load_inputs(ds, args.device, args.archive, DEV)
                develop(folder, meta, inputs)
            else:
                locks = frozen_hashes(args.output)
                inputs = load_inputs(ds, args.device, args.archive, CONFIRM)
                confirm(folder, meta, inputs, locks)
            del inputs


if __name__ == "__main__":
    main()
