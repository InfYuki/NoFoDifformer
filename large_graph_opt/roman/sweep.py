"""Validation-only sweep of the existing full_hidden NoFo backbone on Roman-empire."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from run import install_full_band
from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from scripts.official_data import load_official_data
from scripts.train import build_training_model
from utils import seed_everything


BASE = dict(architecture="band_residual", optimization="original", norm="layer",
            hidden_dim=128, nlayer=3, nheads=2, dim=16, k=3, num_layers=1,
            num_freq=8, Omega=50., delta_min=.25, weight_penalty=1e-4,
            tran_dropout=.4, feat_dropout=.3, prop_dropout=0., lr=.01, weight_decay=5e-4)
CANDIDATES = {"baseline": {}, "lr003": {"lr": .003}, "feature15": {"feat_dropout": .15},
              "depth2": {"nlayer": 2}, "depth4": {"nlayer": 4},
              "w192": {"hidden_dim": 192}, "weight1e4": {"weight_decay": .0001},
              "w256": {"hidden_dim": 256}, "w384": {"hidden_dim": 384}}


def run(args, arm, split):
    cfg = {**BASE, **CANDIDATES[arm]}
    device = resolve_device(args.device)
    seed_everything(42 + split, device)
    (e, u, x, y), masks = load_official_data("roman-empire", args.data_root / "nofo_cache", split)
    net = build_training_model(SimpleNamespace(**cfg), int(y.max()) + 1, x.shape[1], device)
    install_full_band(net, args.data_root / "roman_empire.npz", len(x), device)
    e, u, x, y = (t.to(device) for t in (e, u, x, y))
    folder = args.out / arm
    path = folder / f"split_{split}.pt"
    if args.replay:
        manifest = json.loads(args.lock.read_text())
        if manifest["arm"] != arm or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][str(split)]:
            raise ValueError("checkpoint does not match the locked manifest")
        state = torch.load(path, map_location=device, weights_only=True)
        if state["config"] != cfg or state["split"] != split:
            raise ValueError("checkpoint configuration or split mismatch")
        net.load_state_dict(state["weights"])
        net.eval()
        ids = torch.as_tensor(masks[1 if args.replay == "valid" else 2], device=device)
        with torch.no_grad():
            pred = net(e, u, x)[ids].argmax(-1)
            print(json.dumps(dict(split=split, arm=arm, partition=args.replay,
                                  correct=int((pred == y[ids]).sum()), n=len(ids))), flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    tr, va = (torch.as_tensor(i, device=device) for i in masks[:2])
    groups = optimizer_groups(net, cfg["weight_decay"], no_decay_freq=False)
    opt = torch.optim.Adam(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, lowest, stale, trace = -1, math.inf, 0, []
    for epoch in range(1, 2001):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(e, u, x)[tr], y[tr])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            logits = net(e, u, x)[va]
            val_loss = F.cross_entropy(logits, y[va]).item()
            hits = int((logits.argmax(-1) == y[va]).sum().item())
        if not math.isfinite(val_loss):
            raise ValueError(f"non-finite validation loss at epoch {epoch}")
        if hits > best:
            best, best_epoch = hits, epoch
            torch.save(dict(weights=net.state_dict(), config=cfg, split=split, seed=42+split,
                            epoch=epoch, correct=hits), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        if epoch == 1 or epoch % 50 == 0:
            trace.append([epoch, loss.item(), val_loss, hits])
        if val_loss < lowest:
            lowest, stale = val_loss, 0
        else:
            stale += 1
        if stale == 300:
            break
    row = dict(arm=arm, split=split, seed=42+split, config=cfg, epochs=epoch,
               best_epoch=best_epoch, correct=best, n=len(va), val_pct=100*best/len(va),
               min_loss=lowest, early_stop_patience=300, budget=2000,
               parameters=sum(p.numel() for p in net.parameters()), trace=trace)
    path.with_suffix(".json").write_text(json.dumps(row, indent=2))
    print(arm, split, epoch, row["val_pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--arms", nargs="+", required=True, choices=CANDIDATES)
    p.add_argument("--splits", type=int, nargs="+", required=True, choices=range(10))
    p.add_argument("--replay", choices=["valid", "test"])
    p.add_argument("--lock", type=Path)
    a = p.parse_args()
    if bool(a.replay) != bool(a.lock):
        p.error("--replay and --lock must be supplied together")
    for name in a.arms:
        for i in a.splits:
            run(a, name, i)
