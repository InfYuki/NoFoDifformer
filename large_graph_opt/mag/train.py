"""Full-batch NoFoDifformer on ogbn-mag. Put the archived src first on PYTHONPATH."""

import argparse
import csv
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import inspect
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.nofo_experimental import optimizer_groups
from nofo_device import accelerator_backend, resolve_device
from scripts.train import build_training_model
from utils import seed_everything


NCLASS = 349


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def tensor(path, device):
    # Copy-on-write mapping avoids both a second host copy and a read-only tensor.
    return torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False)).to(device)


def normalized_propagation(path, device, method, chunk):
    """Apply S = D^(-1/2) A D^(-1/2) and its exact symmetric adjoint."""
    adj = sp.load_npz(path).tocsr().astype(np.float32, copy=False)
    adj.sum_duplicates()
    adj.eliminate_zeros()
    scale = np.asarray(adj.sum(axis=1)).ravel()
    scale = np.divide(1., np.sqrt(scale), out=np.zeros_like(scale), where=scale > 0)
    for start in range(0, len(scale), 32768):
        stop = min(start + 32768, len(scale))
        ptr = adj.indptr[start:stop + 1]
        section = slice(ptr[0], ptr[-1])
        adj.data[section] *= np.repeat(scale[start:stop], np.diff(ptr)) * scale[adj.indices[section]]
    if method == "scipy":
        def aggregate(x):
            return torch.from_numpy(adj @ x.detach().cpu().numpy()).to(x.device)
    else:
        row = torch.as_tensor(np.repeat(np.arange(len(scale), dtype=np.int64), np.diff(adj.indptr)), device=device)
        col = torch.as_tensor(adj.indices, dtype=torch.long, device=device)
        weight = torch.as_tensor(adj.data, device=device).unsqueeze(1)

        def aggregate(x):
            output = torch.zeros_like(x)
            for start in range(0, len(row), chunk):
                section = slice(start, start + chunk)
                messages = torch.index_select(x, 0, col[section]) * weight[section]
                output.index_add_(0, row[section], messages)
            return output

    class SymmetricAggregation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return aggregate(x)

        @staticmethod
        def backward(ctx, grad):
            return aggregate(grad.contiguous())

    return SymmetricAggregation.apply


def build(cfg, nfeatures, device):
    config = SimpleNamespace(
        architecture="band_residual", optimization="original", nlayer=cfg["depth"],
        hidden_dim=cfg["width"], dim=16, nheads=cfg["heads"], k=3, num_layers=1,
        num_freq=8, Omega=50., delta_min=.25, weight_penalty=1e-4,
        tran_dropout=cfg["dropout"], feat_dropout=cfg["feature_dropout"], prop_dropout=0., norm="layer",
    )
    net = build_training_model(config, NCLASS, nfeatures, device)
    if cfg["quadratic"]:
        net.quadratic_gain = torch.nn.Parameter(net.band_coeff.new_zeros(cfg["width"]))
    return net


def logits(net, x, e, u, propagate, nodes, checkpoint_blocks):
    # This is the full-band baseline used on ogbn-arxiv. The linear frequency
    # bands act on the entire graph; the learned nonharmonic residual uses U.
    h = net.linear_encoder(net.feat_dp1(x))
    depth = net.depth_logits.softmax(0)
    out = depth[0] * h
    response = net.alpha(torch.cat(net.eig_encoder(e), dim=1))

    def block(hidden, learned, layer):
        lo, hi = net.band_coeff.unbind()
        neighbors = propagate(hidden)
        filtered = .5 * ((lo + hi) * hidden + (lo - hi) * neighbors)
        if hasattr(net, "quadratic_gain"):
            filtered = filtered + net.quadratic_gain * (hidden - propagate(neighbors))
        filtered = filtered + u @ (learned * (u.T @ hidden))
        return net.transformer_encoder(hidden, net.prop_dropout(filtered), layer)

    for layer in range(net.nlayer):
        if checkpoint_blocks and net.training:
            h = checkpoint(partial(block, layer=layer), h, response, use_reentrant=False, preserve_rng_state=True)
        else:
            h = block(h, response, layer)
        out = out + depth[layer + 1] * h
    return net.classify(net.feat_dp2(out.index_select(0, nodes)))


def resources(device):
    backend = accelerator_backend(device)
    if backend is not None:
        backend.synchronize(device)
    result = dict(peak_allocated_bytes=int(backend.max_memory_allocated(device)) if backend else None,
                  peak_reserved_bytes=int(backend.max_memory_reserved(device)) if backend else None)
    if sys.platform.startswith("linux"):
        import resource
        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


@torch.no_grad()
def evaluate(forward, idx, targets, save_predictions=None):
    pred = forward(idx)
    loss = F.cross_entropy(pred, targets).item()
    labels = pred.argmax(1)
    hits = int((labels == targets).sum().item())
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    if save_predictions is not None:
        tmp = save_predictions.with_suffix(".npy.tmp")
        with tmp.open("wb") as stream:
            np.save(stream, labels.cpu().numpy().astype(np.int32), allow_pickle=False)
        os.replace(tmp, save_predictions)
    return dict(loss=loss, hits=hits, count=len(targets), accuracy=hits / len(targets))


def run_training(args, cfg, net, forward, train, valid, identity, device):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "inputs.json", identity)
    optimizer = torch.optim.Adam(optimizer_groups(net, cfg["decay"]), lr=cfg["lr"])
    best_hits = -1
    start = time.monotonic()
    grad_norms = {}
    with (out / "epochs.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = ["epoch", "optimizer_steps", "train_loss", "valid_loss", "valid_hits", "valid_count",
                  "valid_accuracy", "seconds", "elapsed_seconds", *resources(device)]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(forward(train[0]), train[1])
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite training loss on epoch {epoch}")
            loss.backward()
            if epoch == 1:
                grad_norms = {name: float(dict(net.named_parameters())[name].grad.norm().item()) for name in (
                    "linear_encoder.weight", "eig_encoder.freq_deltas_layers.0", "band_coeff",
                    "mha.linear_q1.weight", "mha.linear_q2.weight", "classify.weight")}
                if not all(math.isfinite(val) for val in grad_norms.values()):
                    raise FloatingPointError(f"Nonfinite first-step gradient norms: {grad_norms}")
                write_json(out / "first_step_gradients.json", grad_norms)
            optimizer.step()
            net.eval()
            val = evaluate(forward, *valid)
            if val["hits"] > best_hits:
                best_hits, best_epoch = val["hits"], epoch
                tmp = out / "best.pt.tmp"
                state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
                torch.save(dict(state=state, config=cfg, epoch=epoch, valid=val), tmp)
                os.replace(tmp, out / "best.pt")
            memory = resources(device)
            now = time.monotonic()
            row = dict(epoch=epoch, optimizer_steps=epoch, train_loss=loss_value, valid_loss=val["loss"],
                       valid_hits=val["hits"], valid_count=val["count"], valid_accuracy=val["accuracy"],
                       seconds=now - tick, elapsed_seconds=now - start, **memory)
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    result = dict(optimizer_steps=epoch, epoch_best=best_epoch, validation_hits=best_hits,
                  validation_count=len(valid[1]), validation=best_hits / len(valid[1]),
                  selection="largest official validation hit count, earliest tie", elapsed_seconds=now - start,
                  parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  device=str(device), torch_version=str(torch.__version__), python_version=platform.python_version(),
                  **memory)
    write_json(out / "result.json", result)
    lock = dict(checkpoint_sha256=digest(out / "best.pt"), inputs_sha256=digest(out / "inputs.json"),
                epoch=best_epoch, validation_hits=best_hits, validation_count=len(valid[1]))
    write_json(out / "lock.json", lock)
    print(json.dumps(result, allow_nan=False), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "test"))
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--basis", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="New run directory for train; locked run directory for test")
    p.add_argument("--view", choices=("paper", "full"), default="full")
    p.add_argument("--device", default="npu:0")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dropout", type=float, default=.3)
    p.add_argument("--feature-dropout", type=float, default=.2)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--decay", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--edge-chunk", type=int, default=262144)
    p.add_argument("--aggregation", choices=("scatter", "scipy"), default="scatter")
    p.add_argument("--quadratic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=True)
    return p


def load_split(data, split, meta, device):
    paths = [data / f"{split}.npy", data / f"y_{split}.npy"]
    recorded = meta["splits"][split]
    fingerprints = {key: digest(path) for key, path in zip(("ids_sha256", "labels_sha256"), paths)}
    if any(recorded[key] != value for key, value in fingerprints.items()):
        raise ValueError(f"Cache fingerprint mismatch for {split}")
    rows, y = [np.load(path, mmap_mode="c", allow_pickle=False).reshape(-1) for path in paths]
    if (rows.dtype.kind not in "iu" or y.dtype.kind not in "iu" or not len(rows) or
            len(rows) != len(y) or len(rows) != recorded["count"] or
            rows.min() < 0 or rows.max() >= meta["num_nodes_by_type"]["paper"] or
            y.min() < 0 or y.max() >= NCLASS):
        raise ValueError(f"Invalid labeled-paper rows for {split}")
    return tuple(torch.as_tensor(arr, dtype=torch.long, device=device) for arr in (rows, y))


def main():
    args = parser().parse_args()
    device = resolve_device(args.device)
    out = args.out
    if args.action == "train":
        if out.exists():
            raise FileExistsError(f"Training requires a fresh run directory: {out}")
        cfg = {k: v for k, v in vars(args).items() if k not in {"action", "data", "basis", "out", "device"}}
        if min(cfg[k] for k in ("depth", "width", "heads", "edge_chunk", "epochs", "patience")) < 1:
            raise ValueError("Depth, width, heads, edge chunk, epochs and patience must be positive")
    else:
        lock = json.loads((out / "lock.json").read_text())
        if digest(out / "best.pt") != lock["checkpoint_sha256"] or digest(out / "inputs.json") != lock["inputs_sha256"]:
            raise ValueError("Frozen checkpoint or input record differs from validation lock")
        ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if (ckpt["epoch"], ckpt["valid"]["hits"], ckpt["valid"]["count"]) != (
                lock["epoch"], lock["validation_hits"], lock["validation_count"]):
            raise ValueError("Checkpoint epoch or validation score differs from lock")
    seed_everything(cfg["seed"], device)
    data = args.data
    view = data / cfg["view"]
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    if (meta["dataset"], meta["split"], meta["num_classes"]) != ("ogbn-mag", "time", NCLASS):
        raise ValueError("Expected the ogbn-mag official time split with 349 venue classes")
    names = ("e", "u")
    basis_record = json.loads((args.basis / "diagnostics.json").read_text())
    hashes = {f"{name}_sha256": digest(args.basis / f"{name}.npy") for name in names}
    hashes["adj_sha256"] = digest(view / "adj.npz")
    if any(basis_record[k] != value for k, value in hashes.items()):
        raise ValueError("Basis files or adjacency differ from basis diagnostics")
    identity = dict(**hashes, metadata_sha256=digest(data / "metadata.json"), x_sha256=digest(view / "x.npy"),
                    view=cfg["view"], nodes=basis_record["nodes"], rank=basis_record["rank"],
                    split=meta["split"], train_count=meta["splits"]["train"]["count"],
                    valid_count=meta["splits"]["valid"]["count"], train_source_sha256=digest(Path(__file__)))
    if args.action == "test" and identity != json.loads((out / "inputs.json").read_text()):
        raise ValueError("Graph, basis, features, trainer or split differs from frozen training inputs")
    x = tensor(view / "x.npy", device)
    e, u = [tensor(args.basis / f"{name}.npy", device) for name in names]
    expected = meta["num_nodes_by_type"]["paper"] if cfg["view"] == "paper" else sum(meta["num_nodes_by_type"].values())
    if (x.ndim != 2 or e.ndim != 1 or u.shape != (len(x), len(e)) or len(x) != expected or
            (len(x), len(e)) != (identity["nodes"], identity["rank"])):
        raise ValueError("Inconsistent entity or spectral dimensions")
    propagate = normalized_propagation(view / "adj.npz", device, cfg["aggregation"], cfg["edge_chunk"])
    net = build(cfg, x.shape[1], device)
    forward = partial(logits, net, x, e, u, propagate, checkpoint_blocks=cfg["checkpoint_blocks"])
    valid = load_split(data, "valid", meta, device)
    print(json.dumps(dict(action=args.action, device=str(device), nodes=len(x), rank=len(e),
                          input_width=x.shape[1], backbone_source=inspect.getfile(type(net)), **cfg)), flush=True)
    if args.action == "train":
        train = load_split(data, "train", meta, device)
        return run_training(args, cfg, net, forward, train, valid, identity, device)
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval()
    replay = evaluate(forward, *valid)
    if replay["hits"] != lock["validation_hits"]:
        raise ValueError(f"Locked validation hits {lock['validation_hits']}, replay got {replay['hits']}")
    targets = load_split(data, "test", meta, device)
    pred_path = out / "test_predictions.npy"
    result = evaluate(forward, *targets, save_predictions=pred_path)
    result.update(epoch=lock["epoch"], checkpoint_sha256=lock["checkpoint_sha256"], validation_replay=replay,
                  predictions_sha256=digest(pred_path), split="test", test_inputs=meta["splits"]["test"],
                  **resources(device))
    write_json(out / "test.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
