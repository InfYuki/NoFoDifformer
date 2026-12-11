"""Fit or replay a locally enriched full-band model on an official Roman split."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from local_graph import install_local_path, topology_features
from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from scripts.official_data import load_official_data
from scripts.prepare_large_graphs import laplacian
from scripts.train import build_training_model
from utils import seed_everything


def run(args):
    split = args.split
    seed_everything(42 + split, device := resolve_device(args.device))
    (e, u, x, y), (tr, va, te) = load_official_data("roman-empire", args.data / "nofo_cache", split)
    nclass = int(y.max()) + 1
    cfg = SimpleNamespace(architecture="band_residual", optimization="original", nlayer=args.layers,
                          hidden_dim=args.width, dim=16, nheads=2, k=3, num_layers=1, num_freq=8,
                          Omega=50., delta_min=.25, weight_penalty=1e-4, tran_dropout=args.dropout,
                          feat_dropout=args.feat_drop, prop_dropout=0., norm="layer")
    model = build_training_model(cfg, nclass, x.shape[1], device)
    with np.load(args.data / "roman_empire.npz") as z:
        lap, _ = laplacian(z["edges"], len(x))
    adj = (sp.eye(len(x), format="csr") - lap).tocoo()
    adj.eliminate_zeros()
    row, col = (torch.as_tensor(v.astype(np.int64), device=device) for v in (adj.row, adj.col))
    value = torch.as_tensor(adj.data.astype(np.float32), device=device).unsqueeze(1)
    def propagate(h):
        return torch.zeros_like(h).index_add(0, row, h.index_select(0, col) * value)
    features = topology_features(adj) if args.mode in {"both", "structure", "structure_gated"} else None
    install_local_path(model, propagate, args.mode, features)
    e, u, x, y, tr, va = [torch.as_tensor(t, device=device) for t in (e, u, x, y, tr, va)]
    dest = args.out / f"{args.mode}-{split}"
    args.out.mkdir(exist_ok=True, parents=True)
    if args.replay:
        model.load_state_dict(torch.load(args.replay, map_location=device, weights_only=True))
        idx = va if args.replay_set == "valid" else torch.as_tensor(te, device=device)
        model.eval()
        with torch.no_grad():
            correct = int((model(e,u,x)[idx].argmax(1) == y[idx]).sum().item())
        print(json.dumps(dict(mode=args.mode, split=split, set=args.replay_set,
                              correct=correct, size=len(idx), accuracy=correct / len(idx))))
        return
    optimizer = torch.optim.Adam(optimizer_groups(model, 5e-4, no_decay_freq=False),
                                 lr=args.lr, weight_decay=5e-4)
    best, min_loss, stale, trace = -1., math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(e,u,x)[tr], y[tr])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(e,u,x)[va]
            val_loss = F.cross_entropy(pred, y[va]).item()
            acc = (pred.argmax(1) == y[va]).float().mean().item()
        if not math.isfinite(val_loss):
            raise ArithmeticError(f"nonfinite validation loss at epoch {epoch}")
        if epoch == 1 or epoch % 50 == 0:
            trace.append([epoch, loss.item(), val_loss, acc])
        if acc > best:
            best, best_epoch = acc, epoch
            torch.save(model.state_dict(), dest.with_suffix(".pt"))
        if val_loss < min_loss:
            min_loss, stale = val_loss, 0
        else:
            stale += 1
        if stale == args.patience:
            break
    result = dict(mode=args.mode,split=split,seed=42+split,valid=best,best_epoch=best_epoch,
                  epochs_run=epoch,config=vars(cfg),budget=args.epochs,patience=args.patience,lr=args.lr,
                  weight_decay=5e-4,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  trace=trace,trace_columns=["epoch","train_loss","val_loss","val_accuracy"])
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(args.mode, split, best_epoch, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--mode", choices=["baseline","local","structure","both","structure_gated"], required=True)
    p.add_argument("--split", type=int, choices=range(10), required=True)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=.4)
    p.add_argument("--feat-drop", type=float, default=.3)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=300)
    p.add_argument("--replay", type=Path)
    p.add_argument("--replay-set", choices=["valid","test"], default="valid")
    run(p.parse_args())
