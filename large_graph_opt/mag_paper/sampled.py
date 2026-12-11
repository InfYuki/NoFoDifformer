"""Uniform full-entity minibatches for the archived original NoFoDifformer; exact full-graph evaluation."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.mag import train as base
from large_graph_opt.mag_paper import train as paper


def forward(net, x, e, u, nodes, population):
    """Use the original modules. Both global sums get N/B only when sampling."""
    h = net.linear_encoder(net.feat_dp1(x))
    response = net.alpha(torch.cat(net.eig_encoder(e), dim=1))
    scale = population / len(x)
    # att_dropout receives the two K.T @ V summaries in the archived operator.
    # Scaling after dropout is equivalent to scaling its input by this scalar.
    handle = None
    if scale != 1:
        handle = net.mha.att_dropout.register_forward_hook(lambda module, args, out: out * scale)
    try:
        for layer in range(net.nlayer):
            moment = u.T @ h
            if scale != 1:
                moment = moment * scale
            spectral = u @ (response * moment)
            h = net.transformer_encoder(h, net.prop_dropout(spectral), layer)
    finally:
        if handle is not None:
            handle.remove()
    return net.classify(net.feat_dp2(h.index_select(0, nodes)))


def measured(net, x, e, u, split):
    # One invocation on *all* hidden rows for every layer; select papers only
    # at the pointwise classifier. No minibatch approximation at inference.
    net.eval()
    rows, labels = split
    with torch.no_grad():
        logits = forward(net, x, e, u, rows, len(x))
        loss = F.cross_entropy(logits, labels).item()
        pred = logits.argmax(1)
        hits = int(pred.eq(labels).sum().item())
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite full-graph evaluation loss")
    return dict(hits=hits, count=len(rows), accuracy=hits / len(rows), loss=loss), pred.cpu().numpy().astype(np.int32)


def save_array(path, array):
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


def fit(args, cfg, net, x, e, u, training, validation, identity):
    out, device = args.out, x.device
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", cfg)
    base.write_json(out / "inputs.json", identity)
    indices, labels = (v.cpu().numpy() for v in training)
    official = np.full(len(x), -1, dtype=np.int64)
    official[indices] = labels
    shuffle = np.random.default_rng(cfg["seed"])
    batches = math.ceil(len(x) / cfg["batch_size"])
    optimizer = torch.optim.Adam(base.optimizer_groups(net, cfg["decay"]), lr=cfg["lr"])
    best, best_epoch, steps = -1, 0, 0
    start = time.monotonic()
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        keys = ["epoch", "optimizer_steps", "train_items", "entities_visited", "train_loss", "valid_loss",
                "valid_hits", "valid_count", "valid_accuracy", "seconds", "elapsed_seconds",
                *base.resources(device).keys()]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            net.train()
            tick = time.monotonic()
            order = shuffle.permutation(len(x))
            loss_sum = torch.zeros((), device=device)
            seen = 0
            for batch in np.array_split(order, batches):
                targets = official[batch]
                positions = np.flatnonzero(targets >= 0)
                if not len(positions):
                    continue
                rows = torch.as_tensor(batch, device=device, dtype=torch.long)
                subset = torch.as_tensor(positions, device=device, dtype=torch.long)
                target = torch.as_tensor(targets[positions], device=device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                logits = forward(net, x.index_select(0, rows), e, u.index_select(0, rows), subset, len(x))
                loss = F.cross_entropy(logits, target)
                loss.backward()
                if steps == 0:
                    grads = {k: v.grad.norm().item() for k, v in net.named_parameters() if v.grad is not None}
                    base.write_json(out / "first_step_gradients.json", grads)
                optimizer.step()
                loss_sum += loss.detach() * len(positions)
                seen += len(positions)
                steps += 1
            train_loss = loss_sum.item() / len(indices)
            if seen != len(indices) or not math.isfinite(train_loss):
                raise ValueError("Training row coverage or loss failed")
            valid, pred = measured(net, x, e, u, validation)
            if valid["hits"] > best:
                best, best_epoch = valid["hits"], epoch
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                tmp = out / "best.pt.tmp"
                torch.save(dict(state=state, epoch=epoch, valid=valid, config=cfg), tmp)
                os.replace(tmp, out / "best.pt")
                save_array(out / "valid_predictions.npy", pred)
            now = time.monotonic()
            memory = base.resources(device)
            row = dict(epoch=epoch, optimizer_steps=steps, train_items=seen, entities_visited=len(order),
                       train_loss=train_loss, valid_loss=valid["loss"], valid_hits=valid["hits"],
                       valid_count=valid["count"], valid_accuracy=valid["accuracy"], seconds=now - tick,
                       elapsed_seconds=now - start, **memory)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(seed=cfg["seed"], epochs=epoch, optimizer_steps=steps, epoch_best=best_epoch,
                  validation_hits=best, validation_count=valid["count"], validation=best / valid["count"],
                  selection="Largest full-graph validation hits; earliest tie", train_count=seen, entity_count=len(x),
                  rank=len(e), device=str(device), elapsed_seconds=now - start, **memory,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    base.write_json(out / "result.json", result)
    lock = dict(epoch=best_epoch, validation_hits=best, validation_count=valid["count"],
                checkpoint_sha256=base.digest(out / "best.pt"), inputs_sha256=base.digest(out / "inputs.json"),
                result_sha256=base.digest(out / "result.json"), config_sha256=base.digest(out / "config.json"),
                validation_predictions_sha256=base.digest(out / "valid_predictions.npy"))
    base.write_json(out / "lock.json", lock)
    print(json.dumps(result), flush=True)


def run(args):
    if args.action == "train":
        if args.out.exists():
            raise FileExistsError(args.out)
        cfg = {k: v for k, v in vars(args).items() if k not in ("data", "basis", "out", "device", "action")}
        cfg.update(architecture="original", view="full", quadratic=False,
                   train_sampling="Uniform permutation of all entities; near-equal nonoverlapping batches",
                   global_sum_scale="N/B for U_B.T H_B and both batch K.T V; full-graph inference")
        if (min(cfg[k] for k in ("depth", "width", "heads", "k", "num_freq", "num_layers", "dim", "batch_size",
                                 "epochs", "patience")) < 1 or cfg["dim"] % 2 or not 0 <= cfg["seed"] < 2**32
                or cfg["width"] < cfg["heads"] or not 0 < cfg["lr"] < math.inf or not 0 <= cfg["decay"] < math.inf
                or not 0 < cfg["omega"] < math.inf or not 0 <= cfg["delta_min"] < math.inf
                or any(not 0 <= cfg[k] < 1 for k in ("feature_dropout", "dropout", "prop_dropout"))):
            raise ValueError("Invalid optimizer, model, spectral or sampling settings")
    else:
        ckpt, lock = paper.load_locked(args.out)
        cfg = ckpt["config"]
    meta = paper.read(args.data / "metadata.json")
    if (meta["dataset"], meta["split"], meta["num_classes"]) != ("ogbn-mag", "time", 349):
        raise ValueError("Expected official ogbn-mag time split")
    device = base.resolve_device(args.device)
    base.seed_everything(cfg["seed"], device)
    x = base.tensor(args.data / "full" / "x.npy", device)
    u = base.tensor(args.basis / "u.npy", device)
    e = base.tensor(args.basis / "e.npy", device)
    if (x.ndim != 2 or e.ndim != 1 or u.shape != (len(x), len(e))
            or len(x) != sum(meta["num_nodes_by_type"].values()) or meta["offsets"]["paper"] != 0):
        raise ValueError("Expected features and spectral rows for every MAG entity, papers first")
    net = paper.build(cfg, x.shape[1], device)
    if hasattr(net, "band_coeff") or hasattr(net, "depth_logits") or hasattr(net, "quadratic_gain"):
        raise ValueError("Expected the archived original architecture")
    identity = paper.inputs(args, cfg, meta, net)
    if (len(x), len(e)) != (identity["nodes"], identity["rank"]):
        raise ValueError("Basis dimensions differ from its diagnostics")
    if cfg["rank"] is not None:
        rank = cfg["rank"]
        if not 1 <= rank <= len(e):
            raise ValueError("Requested rank outside cached eigensystem")
        lo, hi = (rank + 1) // 2, rank // 2
        cols = list(range(lo)) + list(range(len(e) - hi, len(e)))
        select = torch.tensor(cols, device=device)
        e, u = e.index_select(0, select), u.index_select(1, select)
        identity.update(basis_rank=identity["rank"], rank=rank, selected_columns=cols)
    identity.update(full_trainer_sha256=identity["train_source_sha256"], train_source_sha256=base.digest(Path(__file__)))
    valid_set = base.load_split(args.data, "valid", meta, device)
    if args.action == "train":
        return fit(args, cfg, net, x, e, u, base.load_split(args.data, "train", meta, device), valid_set, identity)
    if identity != paper.read(args.out / "inputs.json"):
        raise ValueError("Frozen input, eigensystem or model source changed")
    net.load_state_dict(ckpt["state"], strict=True)
    replay, pred = measured(net, x, e, u, valid_set)
    if (replay["hits"] != lock["validation_hits"] or
            not np.array_equal(pred, np.load(args.out / "valid_predictions.npy", allow_pickle=False))):
        raise ValueError("Full-graph validation prediction replay failed")
    test_set = base.load_split(args.data, "test", meta, device)
    result, test_pred = measured(net, x, e, u, test_set)
    path = args.out / "test_predictions.npy"
    save_array(path, test_pred)
    result.update(epoch=lock["epoch"], split="test", checkpoint_sha256=lock["checkpoint_sha256"],
                  validation_replay=replay, predictions_sha256=base.digest(path),
                  test_inputs=meta["splits"]["test"], lock_sha256=base.digest(args.out / "lock.json"),
                  **base.resources(device))
    base.write_json(args.out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "test"))
    for arg in ("data", "basis", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--device", default="npu:0")
    for arg, default in (("width", 96), ("depth", 1), ("heads", 1), ("dim", 16), ("num-layers", 1), ("k", 3),
                         ("num-freq", 8), ("batch-size", 16384), ("epochs", 30), ("patience", 8), ("seed", 42)):
        p.add_argument("--" + arg, type=int, default=default)
    p.add_argument("--rank", type=int, help="Keep low/high ends of the cached basis, all by default")
    for arg, default in (("lr", .001), ("decay", .0005), ("dropout", .3), ("feature-dropout", .2),
                         ("prop-dropout", 0.), ("omega", 50.), ("delta-min", .25)):
        p.add_argument("--" + arg, type=float, default=default)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
