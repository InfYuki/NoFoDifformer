"""Paired validation experiments with a frozen, independent confirmation phase."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nofo_device import resolve_device
from ablations.models import init_linear
from ablations.protocol import DATASETS, ROOT, accuracy, get_split, seed_all
from models.nofo_experimental import ExperimentalGrokFormer, optimizer_groups

ARMS = ("original", "freq_no_decay", "unit_alpha", "second_off", "grok")
DEV = (11, 12, 13)
CONFIRM = tuple(range(101, 111))
SCALES = (1.0, 0.5)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    temp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def historical(folder, ds):
    pools = {"nofo": {}, "grok": {}}
    for seed in range(1, 11):
        record = read(folder / "matched" / ds / ("%02d.selection.json" % seed))
        for method, pool in pools.items():
            for row in record["methods"][method]["candidates"]:
                index = row["candidate"]
                cfg, scores, losses = pool.setdefault(index, (row["config"], [], []))
                if cfg != row["config"]:
                    raise ValueError("Candidate configuration changed across seeds")
                scores.append(row["val_accuracy"])
                losses.append(row["val_loss"])
    result = {}
    for method, pool in pools.items():
        if len(pool) != 8 or any(len(scores) != 10 for _, scores, _ in pool.values()):
            raise ValueError("Expected eight candidates with ten validation scores each")
        index = max(pool, key=lambda i: (sum(pool[i][1]), -sum(pool[i][2]), -i))
        result[method] = dict(candidate=index, config=pool[index][0],
                              means={str(i): float(np.mean(v[1])) for i, v in pool.items()},
                              mean_losses={str(i): float(np.mean(v[2])) for i, v in pool.items()})
    return result


def trial_path(folder, stage, seed, arm, scale):
    return folder / stage / str(seed) / ("%s_lr%g" % (arm, scale))


def model_for(arm, cfg, nclass, nfeat, device, grok):
    if arm in ("band_residual", "band_no_decay"):
        from models.nofo_multiscale import build_candidate
        return build_candidate("band_residual", cfg, nclass, nfeat, device)
    kw = {k: v for k, v in cfg.items() if k not in ("epoch", "patience", "lr", "weight_decay")}
    if arm == "grok":
        model = grok(nclass, nfeat, **kw)
    else:
        model = ExperimentalGrokFormer(nclass, nfeat, disable_second_term=arm == "second_off", **kw)
    model = model.to(device)
    model.apply(init_linear)
    if arm == "unit_alpha":
        with torch.no_grad():
            model.alpha.weight.div_(model.alpha.weight.norm().clamp_min(1e-12))
    return model


@torch.no_grad()
def diagnostics(net, graph, ref, wd):
    bank = net.eig_encoder
    omega = torch.cat([bank._construct_freqs(i).reshape(-1) for i in range(bank.num_layers)])
    raw = torch.cat([p.reshape(-1) for p in bank.freq_deltas_layers])
    grad = torch.cat([p.grad.reshape(-1) for p in bank.freq_deltas_layers])
    h = net.alpha(torch.cat(bank(graph[0]), dim=1))
    decay = wd * raw
    return dict(omega=omega.cpu().tolist(), omega_drift=(omega - ref).norm().item(),
                response_rms=h.square().mean().sqrt().item(), delta_grad_norm=grad.norm().item(),
                delta_decay_norm=decay.norm().item(),
                decay_dominant_fraction=(decay.abs() > grad.abs()).float().mean().item())


def check_record_device(record, device, path):
    recorded = record.get("device")
    if recorded is None:
        if device.type in ("cpu", "cuda"):
            return "unknown"
        raise ValueError(f"{path} has no recorded training device for {device}")
    if recorded != str(device):
        raise ValueError(f"{path} records {recorded}, requested {device}")
    return recorded


def train(folder, stage, arm, scale, seed, cfg, graph, labels, ix, hashes, grok, selection_device=None):
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    identity = dict(arm=arm, lr_scale=scale, seed=seed, config=cfg, split_hashes=hashes)
    if result.exists():
        old = read(result)
        check_record_device(old, labels.device, result)
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("Incompatible prior result at %s" % folder)
        return
    seed_all(seed, labels.device)
    net = model_for(arm, cfg, int(labels.max()) + 1, graph[2].size(1), labels.device, grok)
    no_decay_freq = arm in ("freq_no_decay", "band_no_decay")
    groups = (net.parameters() if arm == "grok" else
              optimizer_groups(net, cfg["weight_decay"], no_decay_freq=no_decay_freq))
    opt = torch.optim.Adam(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va, te = ix
    best_acc, best_loss, age = -1., float("inf"), 0
    trace = {}
    if arm != "grok":
        bank = net.eig_encoder
        with torch.no_grad():
            ref = torch.cat([bank._construct_freqs(i).reshape(-1) for i in range(bank.num_layers)])
    for step in range(cfg["epoch"]):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(*graph)[tr], labels[tr])
        loss.backward()
        if arm != "grok" and step in (0, 1, 5, 25, 100):
            trace[str(step)] = diagnostics(net, graph, ref, 0 if no_decay_freq else cfg["weight_decay"])
            if step == 0:
                net.eval()
                with torch.no_grad():
                    initial = net(*graph)[va]
                    previous_validation = (F.cross_entropy(initial, labels[va]).item(), accuracy(initial, labels[va]))
            trace[str(step)].update(val_ce=previous_validation[0], val_acc=previous_validation[1])
        opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(*graph)[va]
            ce, acc = F.cross_entropy(pred, labels[va]).item(), accuracy(pred, labels[va])
        previous_validation = (ce, acc)
        if not np.isfinite(ce):
            raise ValueError("Non-finite validation loss at %s" % folder)
        if acc > best_acc:
            best_acc, best_ce, best_epoch = acc, ce, step + 1
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ce < best_loss:
            best_loss, age = ce, 0
        else:
            age += 1
        if age >= cfg["patience"]:
            break
    tmp = folder / ("best.%d.tmp" % os.getpid())
    torch.save(state, tmp)
    tmp.replace(folder / "best.pt")
    metrics = dict(identity, device=str(labels.device), epochs=step+1, epoch=best_epoch, val_accuracy=best_acc, val_loss=best_ce,
                   diagnostics=trace, parameters=sum(p.numel() for p in net.parameters()))
    if stage == "confirm":
        net.load_state_dict(state)
        with torch.no_grad():
            metrics["test_accuracy"] = accuracy(net(*graph)[te], labels[te])
    if selection_device is not None:
        metrics["selection_device"] = selection_device
    write(result, metrics)
    print(stage, seed, arm, scale, best_acc, metrics.get("test_accuracy", ""), flush=True)


def freeze(folder, arms):
    scored = []
    devices = set()
    for arm in arms:
        for scale in SCALES:
            rows = [read(trial_path(folder, "dev", seed, arm, scale) / "result.json") for seed in DEV]
            devices.update(r.get("device") for r in rows)
            scored.append(dict(arm=arm, scale=scale, config=rows[0]["config"],
                               val_accuracy=float(np.mean([r["val_accuracy"] for r in rows])),
                               val_loss=float(np.mean([r["val_loss"] for r in rows]))))
    known_devices = devices - {None}
    if len(known_devices) > 1 or (None in devices and any(d.startswith("npu") for d in known_devices)):
        raise ValueError("Development results contain incompatible training devices")

    def best(group):
        return max((r for r in scored if r["arm"] in group),
                   key=lambda r: (r["val_accuracy"], -r["val_loss"], r["scale"], -ARMS.index(r["arm"])))
    selection = [best(["original"]), best([a for a in arms if a not in ("original", "grok")]), best(["grok"])]
    path = folder / "frozen.json"
    obj = dict(dev_seeds=DEV, scores=scored, selected=selection)
    if known_devices:
        obj["device"] = known_devices.pop()
    if None in devices:
        obj["device_provenance"] = "unknown"
    if path.exists():
        previous = read(path)
        if "device" not in previous:
            previous.setdefault("device_provenance", "unknown")
        if previous != json.loads(json.dumps(obj)):
            raise ValueError("Selection already frozen with different settings")
        return
    write(path, obj)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--stage", choices=("dev", "freeze", "confirm"), default="dev")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--output", type=Path, default=ROOT / "runs/nofo_candidates")
    p.add_argument("--archive", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    args = p.parse_args()
    folder = args.output / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        freeze(folder, args.arms)
        return
    allowed = CONFIRM if args.stage == "confirm" else DEV
    seeds = args.seeds or allowed
    if not set(seeds).issubset(allowed):
        p.error("Seeds must belong to the specified stage")
    archive = args.archive or next(path for path in (ROOT / "grokformer_reproduction", ROOT / "runs/grokformer_reproduction")
                                   if (path / "matched" / args.dataset / "01.selection.json").is_file())
    spec = importlib.util.spec_from_file_location("official_grok", str(archive / "upstream/model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    device = resolve_device(args.device)
    selection_device = None
    if args.stage == "confirm":
        if args.epochs or args.patience:
            p.error("Confirm uses the frozen epoch and patience")
        frozen = read(folder / "frozen.json")
        selection_device = check_record_device(frozen, device, folder / "frozen.json")
        if frozen.get("device_provenance") == "unknown":
            selection_device = "unknown"
        jobs = [(r["arm"], r["scale"], r["config"]) for r in frozen["selected"]]
    else:
        history = historical(archive, args.dataset)
        write(folder / "historical.json", history)
        jobs = []
        for arm in args.arms:
            for scale in SCALES:
                cfg = history["grok" if arm == "grok" else "nofo"]["config"].copy()
                cfg["lr"] *= scale
                cfg["epoch"] = args.epochs or cfg["epoch"]
                cfg["patience"] = args.patience or cfg["patience"]
                jobs.append((arm, scale, cfg))
    e, u, x, y = torch.load(ROOT / "data" / (args.dataset + ".pt"), map_location="cpu")
    y = y.argmax(1) if y.ndim > 1 and y.size(1) > 1 else y.reshape(-1)
    graph = tuple(t.to(device) for t in (e, u, x))
    del e, u, x
    labels = y.to(device)
    for seed in seeds:
        split = get_split(y, int(y.max()) + 1, seed)
        hashes = [hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in split]
        ix = tuple(i.to(device) for i in split)
        for arm, scale, cfg in jobs:
            train(trial_path(folder, args.stage, seed, arm, scale), args.stage, arm, scale, seed,
                  cfg, graph, labels, ix, hashes, mod.GrokFormer, selection_device=selection_device)


if __name__ == "__main__":
    main()
