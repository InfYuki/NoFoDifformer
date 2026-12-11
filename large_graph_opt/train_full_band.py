"""Train or replay the shared full-band hidden-space NoFo model on an official split.

Run with the 195 NPU branch and roman_diagnostics on PYTHONPATH.
"""
import argparse
import io
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.features import degree_features, undirected_adjacency
from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from roman_diagnostics.run import install_full_band
from scripts.official_data import load_official_data, official_split_id
from scripts.train import build_training_model
from utils import seed_everything


def run(args, split, *, partition=None, build_operator=None, checkpoint_name=None):
    seed = args.seed if args.replay else args.seed + split
    path = args.out / (checkpoint_name or f"{args.dataset}-s{split}-seed{seed}.pt")
    bare = args.replay and args.archived_hidden
    if args.replay and not bare:
        path = args.replay
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SimpleNamespace(**ckpt["model"])
        split, seed, structural = ckpt["split"], ckpt["seed"], ckpt["structural"]
        hops, standardize = ckpt.get("hops", 0), ckpt.get("standardize", False)
        completion = ckpt.get("completion", 0)
        independent = ckpt.get("independent", False)
        if args.dataset != ckpt["dataset"]:
            raise ValueError("dataset does not match the checkpoint")
    else:
        structural = args.structure
        hops, standardize = args.hops, args.standardize
        completion = args.completion
        independent = args.independent
        cfg = SimpleNamespace(
            architecture="band_residual", optimization="original", nlayer=args.depth,
            hidden_dim=args.width, dim=16, nheads=args.heads, k=args.order, num_layers=1,
            num_freq=8, Omega=50., delta_min=.25, weight_penalty=1e-4,
            tran_dropout=args.attention_dropout, feat_dropout=args.feature_dropout,
            prop_dropout=args.propagation_dropout, norm="layer",
        )
    split_id = official_split_id(args.dataset, split, 0)
    dev = resolve_device(args.device)
    seed_everything(seed, dev)
    (e, u, x, y), ids = load_official_data(args.dataset, args.root / "nofo_cache", split_id)
    if partition is not None:
        ids = partition(ids, y)
    source = args.edges if args.edges else args.root / "roman_empire.npz"
    if args.dataset == "ogbn-arxiv" and not args.edges:
        raw = np.loadtxt(args.root / "arxiv/raw/edge.csv.gz", delimiter=",", dtype=np.int32)
        source = io.BytesIO()
        np.savez(source, edges=raw)
        source.seek(0)
        del raw
    if structural or hops or completion:
        with np.load(source) as archive:
            graph = undirected_adjacency(archive["edges"], len(x))
        parts = [x]
        if hops:
            inv_degree = 1 / np.maximum(np.diff(graph.indptr), 1).astype(np.float32)
            state = x.numpy()
            for _ in range(hops):
                state = (graph @ state) * inv_degree[:, None]
                parts.append(torch.from_numpy(state))
        if structural:
            parts.append(torch.from_numpy(degree_features(graph)))
        x = torch.cat(parts, dim=-1)
    if standardize:
        train_x = x[torch.as_tensor(ids[0])]
        x = (x - train_x.mean(0)) / train_x.std(0).clamp_min(1e-6)
    classes = {"ogbn-arxiv": 40, "roman-empire": 18}[args.dataset]
    net = build_training_model(cfg, classes, x.size(1), dev)
    if independent:
        from large_graph_opt.independent_blocks import untie_blocks
        untie_blocks(net)
    if isinstance(source, io.BytesIO):
        source.seek(0)
    if build_operator is not None:
        build_operator(net, source, len(x), dev)
    elif completion:
        from large_graph_opt.spectral_completion import install_completion
        install_completion(net, graph, e, completion)
    else:
        install_full_band(net, source, len(x), dev)
    e, u, x, y = [v.to(dev) for v in (e, u, x, y)]
    if args.replay:
        if bare:
            # Historical full_hidden checkpoints use the documented default architecture.
            net.load_state_dict(torch.load(args.replay, map_location="cpu", weights_only=True))
            meta = json.loads(args.replay.with_suffix(".json").read_text())
            if meta["arm"] != "full_hidden" or meta["split"] != split or meta["config"] != vars(cfg):
                raise ValueError("archived checkpoint configuration or split does not match")
            seed, epoch = meta["seed"], meta["best_epoch"]
        else:
            net.load_state_dict(ckpt["weights"])
            epoch = ckpt["epoch"]
        net.eval()
        index = torch.as_tensor(ids[2 if args.test else 1], device=dev)
        with torch.no_grad():
            correct = int((net(e, u, x)[index].argmax(1) == y[index]).sum().item())
        label = ("development_score" if partition is not None else "test") if args.test else "valid"
        metric = dict(dataset=args.dataset, split=split, seed=seed, partition=label,
                      epoch=epoch, correct=correct, total=len(index), accuracy=correct/len(index))
        print(json.dumps(metric))
        return metric
    tr, va = (torch.as_tensor(idx, device=dev) for idx in ids[:2])
    opt = torch.optim.Adam(optimizer_groups(net, args.decay, no_decay_freq=False), lr=args.lr, weight_decay=args.decay)
    schedule = None
    if args.plateau:
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=.5, patience=args.plateau, min_lr=args.lr/32
        )
    if path.exists():
        raise FileExistsError(path)
    best, min_loss, stale = -1., math.inf, 0
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(e, u, x)[tr], y[tr])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            z = net(e, u, x)[va]
            val_loss = F.cross_entropy(z, y[va]).item()
            acc = (z.argmax(1) == y[va]).float().mean().item()
        if not math.isfinite(val_loss):
            raise ArithmeticError("nonfinite validation loss")
        if schedule is not None:
            schedule.step(val_loss)
        if acc > best:
            best, best_epoch = acc, epoch
            state = dict(weights=net.state_dict(), model=vars(cfg), structural=structural, hops=hops,
                         standardize=standardize, completion=completion, independent=independent, dataset=args.dataset,
                         split=split, seed=seed, epoch=epoch)
            torch.save(state, path.with_suffix(".partial"))
            path.with_suffix(".partial").replace(path)
        if val_loss < min_loss:
            min_loss, stale = val_loss, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    result = dict(dataset=args.dataset, split=split, seed=seed, valid=best, best_epoch=best_epoch,
                  epochs=epoch, seconds=time.monotonic()-start, structural=structural, hops=hops,
                  standardize=standardize, completion=completion, independent=independent, model=vars(cfg),
                  lr=args.lr, decay=args.decay, plateau=args.plateau, final_lr=opt.param_groups[0]["lr"],
                  patience=args.patience, budget=args.epochs,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("roman-empire", "ogbn-arxiv"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--edges", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", type=int, nargs="+", default=[0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--structure", action="store_true")
    p.add_argument("--hops", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--standardize", action="store_true", help="Scale inputs using training nodes only")
    p.add_argument("--completion", type=int, choices=(0, 2, 3), default=0)
    p.add_argument("--independent", action="store_true", help="Train independent attention, gate, and FFN per graph block")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--feature-dropout", type=float, default=.3)
    p.add_argument("--attention-dropout", type=float, default=.4)
    p.add_argument("--propagation-dropout", type=float, default=0.)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--plateau", type=int, default=0, help="Halve LR after this many unimproved validation-loss epochs; 0 disables")
    p.add_argument("--decay", type=float, default=.0005)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=300)
    p.add_argument("--replay", type=Path)
    p.add_argument("--archived-hidden", action="store_true", help="Replay the older full_hidden state-dict format")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test and not a.replay:
        p.error("Testing requires a frozen checkpoint")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.archived_hidden and (not a.replay or len(a.splits) != 1 or a.structure or a.hops or a.completion or a.independent or a.standardize or a.dataset != "roman-empire"):
        p.error("--archived-hidden needs one Roman-empire split and its original checkpoint")
    for s in ([0] if a.replay and not a.archived_hidden else a.splits):
        run(a, s)
