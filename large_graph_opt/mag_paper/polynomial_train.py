"""One-layer original MAG NoFoDifformer with Chebyshev evaluation of its learned spectral response."""

import argparse
import csv
import inspect
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.mag import train as base
from large_graph_opt.mag_paper import sampled, train as paper


def quadrature(order, samples, half_lambda, reference):
    theta = (torch.arange(samples, dtype=torch.float64) + .5) * (math.pi / samples)
    points = (1 + theta.cos()) / (2 if half_lambda else 1)
    transform = (torch.arange(order + 1, dtype=torch.float64)[:, None] * theta).cos() * (2 / samples)
    transform[0] *= .5
    return points.to(reference), transform.to(reference)


def coefficients(net, grid):
    points, transform = grid
    response = net.alpha(torch.cat(net.eig_encoder(points), dim=1))
    return (transform @ response).flatten()


def filter_rows(net, coeff, terms):
    # T_m(L-I)(XW^T + 1b^T) = (T_m X)W^T + (T_m 1)b^T.
    weighted = torch.matmul(coeff.view(1, -1), terms.to(dtype=coeff.dtype)).squeeze(1)
    return F.linear(weighted[:, :-1], net.linear_encoder.weight) + weighted[:, -1:] * net.linear_encoder.bias


def logits(net, x, filtered, nodes, population):
    hidden = net.linear_encoder(net.feat_dp1(x))
    # Only the attention K.T V moment is estimated in sampled training. Each
    # spectral row already includes all graph neighbors through the cached T_m.
    handle = None
    if len(x) != population:
        scale = population / len(x)
        handle = net.mha.att_dropout.register_forward_hook(lambda module, args, out: out * scale)
    try:
        updated = net.transformer_encoder(hidden, net.prop_dropout(filtered), 0)
    finally:
        if handle is not None:
            handle.remove()
    return net.classify(net.feat_dp2(updated.index_select(0, nodes)))


@torch.no_grad()
def evaluate(net, x, bank, grid, split, block):
    net.eval()
    coeff = coefficients(net, grid)
    filtered = x.new_empty((len(x), net.linear_encoder.out_features))
    for start in range(0, len(x), block):
        rows = slice(start, min(start + block, len(x)))
        filtered[rows] = filter_rows(net, coeff, bank[rows])
    nodes, targets = split
    output = logits(net, x, filtered, nodes, len(x))
    loss = F.cross_entropy(output, targets).item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite full-graph evaluation loss")
    pred = output.argmax(1)
    hits = int(pred.eq(targets).sum().item())
    return dict(hits=hits, count=len(nodes), accuracy=hits / len(nodes), loss=loss), pred.cpu().numpy().astype(np.int32)


def fit(args, cfg, net, x, bank, grid, training, validation, identity):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", cfg)
    base.write_json(out / "inputs.json", identity)
    nodes, y = (t.cpu().numpy() for t in training)
    official = np.full(len(x), -1, np.int64)
    official[nodes] = y
    optimizer = torch.optim.Adam(base.optimizer_groups(net, cfg["decay"]), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    batches = math.ceil(len(x) / cfg["batch_size"])
    start = time.monotonic()
    best, best_epoch, steps = -1, 0, 0
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "optimizer_steps", "train_items", "entities_visited", "train_loss", "valid_loss",
                  "valid_hits", "valid_count", "valid_accuracy", "seconds", "elapsed_seconds", *base.resources(x.device)]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            net.train()
            total = x.new_zeros(())
            seen = 0
            for batch in np.array_split(rng.permutation(len(x)), batches):
                positions = np.flatnonzero(official[batch] >= 0)
                if not len(positions):
                    continue
                ids = torch.as_tensor(batch, dtype=torch.long, device=x.device)
                target_rows = torch.as_tensor(positions, dtype=torch.long, device=x.device)
                labels = torch.as_tensor(official[batch[positions]], dtype=torch.long, device=x.device)
                optimizer.zero_grad(set_to_none=True)
                coeff = coefficients(net, grid)
                filtered = filter_rows(net, coeff, bank.index_select(0, ids))
                output = logits(net, x.index_select(0, ids), filtered, target_rows, len(x))
                loss = F.cross_entropy(output, labels)
                loss.backward()
                if steps == 0:
                    grads = {k: p.grad.norm().item() for k, p in net.named_parameters() if p.grad is not None}
                    base.write_json(out / "first_step_gradients.json", grads)
                optimizer.step()
                total += loss.detach() * len(positions)
                steps += 1
                seen += len(positions)
            train_loss = total.item() / len(nodes)
            if seen != len(nodes) or not math.isfinite(train_loss):
                raise ValueError("Training label coverage or loss failed")
            val, pred = evaluate(net, x, bank, grid, validation, cfg["eval_block"])
            if val["hits"] > best:
                best, best_epoch = val["hits"], epoch
                tmp = out / "best.pt.tmp"
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                torch.save(dict(state=state, epoch=epoch, config=cfg, valid=val), tmp)
                os.replace(tmp, out / "best.pt")
                sampled.save_array(out / "valid_predictions.npy", pred)
            memory = base.resources(x.device)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=steps, train_items=seen, entities_visited=len(x),
                       train_loss=train_loss, valid_loss=val["loss"], valid_hits=val["hits"], valid_count=val["count"],
                       valid_accuracy=val["accuracy"], seconds=now-tick, elapsed_seconds=now-start, **memory)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(seed=cfg["seed"], epochs=epoch, optimizer_steps=steps, epoch_best=best_epoch,
                  validation_hits=best, validation_count=val["count"], validation=best/val["count"],
                  selection="Largest full-graph validation hits; earliest tie", train_count=seen, entity_count=len(x),
                  rank=None, chebyshev_order=cfg["order"], device=str(x.device), elapsed_seconds=now-start,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad), **memory)
    base.write_json(out / "result.json", result)
    lock = dict(epoch=best_epoch, validation_hits=best, validation_count=val["count"],
                checkpoint_sha256=base.digest(out / "best.pt"), inputs_sha256=base.digest(out / "inputs.json"),
                result_sha256=base.digest(out / "result.json"), config_sha256=base.digest(out / "config.json"),
                validation_predictions_sha256=base.digest(out / "valid_predictions.npy"))
    base.write_json(out / "lock.json", lock)
    print(json.dumps(result, allow_nan=False), flush=True)


def load_inputs(args, cfg, meta, net, x):
    bank_meta = paper.read(args.bank / "metadata.json")
    hashes = {key: base.digest(path) for key, path in (
        ("data_metadata_sha256", args.data / "metadata.json"), ("adj_sha256", args.data / "full" / "adj.npz"),
        ("x_sha256", args.data / "full" / "x.npy"), ("cheb_sha256", args.bank / "cheb.npy"))}
    if any(bank_meta[k] != v for k, v in hashes.items()):
        raise ValueError("Features, graph or polynomial cache differ from polynomial preparation")
    n, width = x.shape
    shape = (n, bank_meta["order"] + 1, width + 1)
    if ((bank_meta["nodes"], bank_meta["width"]) != (n, width) or tuple(bank_meta["shape"]) != shape
            or bank_meta["labels_opened"] != [] or bank_meta["storage_dtype"] != "float16"
            or bank_meta["recurrence_dtype"] != "float32" or cfg["order"] > bank_meta["order"]):
        raise ValueError("Invalid graph polynomial cache dimensions, order or provenance")
    raw = np.load(args.bank / "cheb.npy", mmap_mode="c", allow_pickle=False)
    if raw.shape != shape or raw.dtype != np.float16:
        raise ValueError("Unexpected Chebyshev tensor shape or dtype")
    bank = torch.empty((n, cfg["order"] + 1, width + 1), dtype=torch.float16, device=x.device)
    for start in range(0, n, cfg["eval_block"]):
        rows = slice(start, min(start + cfg["eval_block"], n))
        bank[rows].copy_(torch.from_numpy(np.ascontiguousarray(raw[rows, :cfg["order"] + 1])))
    modules = {}
    for obj in (type(net), type(net.eig_encoder), type(net.mha), type(net.ffn), base.logits,
                base.build_training_model, base.optimizer_groups, base.seed_everything, base.resolve_device,
                paper.init_linear, paper.build, sampled.save_array):
        if obj.__module__ not in modules:
            modules[obj.__module__] = base.digest(Path(inspect.getfile(obj)))
    splits = {}
    for name in ("train", "valid"):
        for file, key in ((name + ".npy", "ids_sha256"), ("y_" + name + ".npy", "labels_sha256")):
            splits[file] = base.digest(args.data / file)
            if splits[file] != meta["splits"][name][key]:
                raise ValueError(f"Official split changed: {file}")
    identity = dict(**hashes, metadata_sha256=hashes["data_metadata_sha256"],
                    bank_metadata_sha256=base.digest(args.bank / "metadata.json"), view="full", nodes=n, rank=None,
                    order=cfg["order"], bank_order=bank_meta["order"], quadrature=cfg["quadrature"],
                    half_lambda=cfg["half_lambda"], split=meta["split"], split_sha256=splits,
                    train_count=meta["splits"]["train"]["count"], valid_count=meta["splits"]["valid"]["count"],
                    train_source_sha256=base.digest(Path(__file__)), full_trainer_sha256=modules[paper.__name__],
                    module_sha256=modules)
    return bank, identity


def run(args):
    if args.action == "train":
        if args.out.exists():
            raise FileExistsError(args.out)
        cfg = {k: v for k, v in vars(args).items() if k not in ("action", "out", "data", "bank", "device")}
        if cfg["depth"] != 1 or cfg["feature_dropout"] != 0:
            raise ValueError("Precomputed affine polynomial propagation requires depth=1 and feature_dropout=0")
        dims = ("width", "heads", "k", "dim", "num_layers", "num_freq", "epochs", "patience", "batch_size", "eval_block")
        if (min(cfg[k] for k in dims) < 1 or cfg["dim"] % 2 or cfg["width"] < cfg["heads"]
                or cfg["quadrature"] <= cfg["order"] or not 0 <= cfg["seed"] < 2**32
                or not 0 < cfg["omega"] < math.inf or not 0 <= cfg["delta_min"] < math.inf
                or not 0 < cfg["lr"] < math.inf or not 0 <= cfg["decay"] < math.inf
                or any(not 0 <= cfg[k] < 1 for k in ("dropout", "prop_dropout"))):
            raise ValueError("Invalid model, quadrature or training settings")
        cfg.update(architecture="original", view="full", quadratic=False,
                   train_sampling="Uniform full-entity permutation, N/B correction for sampled attention only",
                   spectral_operator="Gauss-Chebyshev truncation of alpha(eig_encoder) on full graph, including bias")
    else:
        ckpt, lock = paper.load_locked(args.out)
        cfg = ckpt["config"]
    meta = paper.read(args.data / "metadata.json")
    if (meta["dataset"], meta["split"], meta["num_classes"], meta["offsets"]["paper"]) != ("ogbn-mag", "time", 349, 0):
        raise ValueError("Expected the official MAG time split with papers first")
    device = base.resolve_device(args.device)
    base.seed_everything(cfg["seed"], device)
    x = base.tensor(args.data / "full" / "x.npy", device)
    if x.shape != (sum(meta["num_nodes_by_type"].values()), meta["feature_width"]) or x.dtype != torch.float32:
        raise ValueError("Invalid full-entity features")
    net = paper.build(cfg, x.shape[1], device)
    bank, identity = load_inputs(args, cfg, meta, net, x)
    grid = quadrature(cfg["order"], cfg["quadrature"], cfg["half_lambda"], x)
    valid = base.load_split(args.data, "valid", meta, device)
    if args.action == "train":
        return fit(args, cfg, net, x, bank, grid, base.load_split(args.data, "train", meta, device), valid, identity)
    if identity != paper.read(args.out / "inputs.json"):
        raise ValueError("Frozen model source, graph, polynomial cache or inputs differ")
    net.load_state_dict(ckpt["state"], strict=True)
    replay, pred = evaluate(net, x, bank, grid, valid, cfg["eval_block"])
    if replay["hits"] != lock["validation_hits"] or not np.array_equal(pred, np.load(args.out / "valid_predictions.npy")):
        raise ValueError("Full-graph validation predictions failed exact replay")
    test = base.load_split(args.data, "test", meta, device)
    result, pred = evaluate(net, x, bank, grid, test, cfg["eval_block"])
    path = args.out / "test_predictions.npy"
    sampled.save_array(path, pred)
    result.update(epoch=lock["epoch"], split="test", checkpoint_sha256=lock["checkpoint_sha256"],
                  validation_replay=replay, predictions_sha256=base.digest(path), test_inputs=meta["splits"]["test"],
                  lock_sha256=base.digest(args.out / "lock.json"), **base.resources(device))
    base.write_json(args.out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "test"))
    for name in ("data", "bank", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--order", choices=(6, 12, 16), type=int, default=12)
    p.add_argument("--half-lambda", action=argparse.BooleanOptionalAction, default=False)
    for name, default in (("width", 96), ("depth", 1), ("heads", 1), ("dim", 16), ("num-layers", 1),
                          ("k", 3), ("num-freq", 8), ("batch-size", 16384), ("epochs", 30), ("patience", 8),
                          ("seed", 42), ("quadrature", 256), ("eval-block", 8192)):
        p.add_argument("--" + name, type=int, default=default)
    for name, default in (("lr", .001), ("decay", .0005), ("dropout", .3), ("feature-dropout", 0.),
                          ("prop-dropout", 0.), ("omega", 50.), ("delta-min", .25)):
        p.add_argument("--" + name, type=float, default=default)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
