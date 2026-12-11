"""Train grouped nonharmonic filters from full-graph polynomial features on official splits."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from scaled_model import ScaledNoFo


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sync(device):
    if device.type == "npu":
        torch.npu.synchronize()


def global_sum(t):
    if dist.is_initialized():
        dist.all_reduce(t)
    return t


def elapsed(start, device):
    sync(device)
    seconds = torch.tensor([time.perf_counter() - start], device=device)
    if dist.is_initialized():
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
    return seconds.item()


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class Tables:
    def __init__(self, args):
        self.root = args.data
        self.x = load(self.root / "x.npy")
        self.map_ids = None
        if args.terms_cache:
            self.terms = load(args.terms_cache / "terms.npy")
            self.map_ids = load(args.terms_cache / "ids.npy")
            if (self.map_ids.dtype != np.int64 or self.map_ids.shape != (len(self.terms),)
                    or np.any(self.map_ids[1:] <= self.map_ids[:-1])):
                raise ValueError("Invalid compact cache index")
        else:
            self.terms = load(self.root / "cheb.npy")
            if len(self.terms) != len(self.x):
                raise ValueError("Full graph cache row mismatch")
        if (self.x.shape[1:] != (128,) or self.x.dtype != np.float32 or self.terms.dtype != np.float16
                or self.terms.ndim not in (3, 4) or self.terms.shape[-2] <= args.order or self.terms.shape[-1] != 129
                or (self.terms.ndim == 4 and (self.terms.shape[1] != 2 or self.map_ids is None))):
            raise ValueError("Unexpected feature shapes or storage dtypes")
        self.graph_roles = 2 if self.terms.ndim == 4 else 1
        self.symmetric = None
        if getattr(args, "symmetric_companion", None):
            self.symmetric = load(args.symmetric_companion / "terms.npy")
            si = load(args.symmetric_companion / "ids.npy")
            if (self.graph_roles != 2 or self.symmetric.dtype != np.float16 or self.symmetric.ndim != 3
                    or self.symmetric.shape[0] != len(self.terms) or self.symmetric.shape[1] <= args.order
                    or self.symmetric.shape[2] != 129 or not np.array_equal(si, self.map_ids)):
                raise ValueError("Symmetric and lifted feature caches must use identical query rows")
            self.graph_roles = 3
        self.order = args.order
        self.label_terms = None
        if getattr(args, "label_cache", None):
            manifest = json.loads((args.label_cache / "metadata.json").read_text())
            hashes = manifest["input_sha256"]
            if (manifest["orders"] != [1, 2] or manifest["label_source"] != "official training labels only"
                    or manifest["self_exclusion"] != "zero own two-hop column before class aggregation; G_ii=0"
                    or set(hashes) != {"train.npy", "y_train.npy", "valid.npy", "test.npy"}
                    or any(hashlib.sha256((self.root / key).read_bytes()).hexdigest() != value
                           for key, value in hashes.items())):
                raise ValueError("Label cache provenance does not match the official splits and training labels")
            self.label_terms = load(args.label_cache / "terms.npy")
            self.label_ids = load(args.label_cache / "ids.npy")
            if (self.graph_roles == 2 or args.order < 2 or self.label_ids.dtype != np.int64
                    or self.label_terms.shape != (len(self.label_ids), 2, 172) or self.label_terms.dtype != np.float16
                    or np.any(self.label_ids[1:] <= self.label_ids[:-1])):
                raise ValueError("Invalid symmetric leave-one-out label cache")

    def split(self, name, rank, world, storage_device):
        ids = load(self.root / (name + ".npy")).reshape(-1)
        labels = load(self.root / ("y_" + name + ".npy")).reshape(-1)
        n = len(ids)
        if (len(labels) != n or n < world or ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= len(self.x) or labels.min() < 0 or labels.max() >= 172
                or len(np.unique(ids)) != n):
            raise ValueError(f"Invalid {name} split")
        lo, hi = n * rank // world, n * (rank + 1) // world
        # Sort local supervised nodes once for sequential disk reads; retain their label alignment.
        ordering = np.argsort(ids[lo:hi])
        rows = ids[lo:hi][ordering]
        term_rows = rows
        if self.map_ids is not None:
            term_rows = np.searchsorted(self.map_ids, rows)
            if np.any(term_rows >= len(self.map_ids)) or not np.array_equal(self.map_ids[term_rows], rows):
                raise ValueError(f"Missing {name} node in compact cache")
        x = torch.empty((len(rows), 128), dtype=torch.float32, device=storage_device)
        role_dims = () if self.graph_roles == 1 else (self.graph_roles,)
        shape = (len(rows), *role_dims, self.order + 1, 129)
        terms = torch.empty(shape, dtype=torch.float16, device=storage_device)
        if self.label_terms is not None:
            label_rows = np.searchsorted(self.label_ids, rows)
            if np.any(label_rows >= len(self.label_ids)) or not np.array_equal(self.label_ids[label_rows], rows):
                raise ValueError(f"Missing {name} node in leave-one-out label cache")
            label_terms = torch.empty((len(rows), 2, 172), dtype=torch.float16, device=storage_device)
        for start in range(0, len(rows), 8192):
            block = slice(start, start + 8192)
            x[block].copy_(torch.from_numpy(self.x[rows[block]]))
            selected = torch.from_numpy(self.terms[term_rows[block], ..., :self.order + 1, :])
            if self.symmetric is None:
                terms[block].copy_(selected)
            else:
                terms[block, 0].copy_(torch.from_numpy(self.symmetric[term_rows[block], :self.order + 1]))
                terms[block, 1:].copy_(selected)
            if self.label_terms is not None:
                label_terms[block].copy_(torch.from_numpy(self.label_terms[label_rows[block]]))
        y = torch.as_tensor(labels[lo:hi][ordering].astype(np.int64), device=storage_device)
        features = (x, terms, y)
        if self.label_terms is not None:
            features += (label_terms,)
        return features, n


def autocast(args, device):
    return torch.autocast(device.type, dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext()


@torch.no_grad()
def evaluate(model, split, args, device):
    model.eval()
    (x, terms, y, *label_terms), n = split
    hits = torch.zeros((), dtype=torch.int64, device=device)
    loss = torch.zeros((), device=device)
    for start in range(0, len(y), args.eval_block):
        block = slice(start, start + args.eval_block)
        with autocast(args, device):
            logits = model(x[block].to(device), terms[block].to(device), *(v[block].to(device) for v in label_terms)).float()
        labels = y[block].to(device)
        loss += F.cross_entropy(logits, labels, reduction="sum")
        hits += (logits.argmax(1) == labels).sum()
    correct, count = global_sum(torch.stack([hits, hits.new_tensor(len(y))])).tolist()
    mean = global_sum(loss).item() / n
    if count != n or not math.isfinite(mean):
        raise RuntimeError("Evaluation count or loss failed validation")
    return dict(count=n, hits=correct, accuracy=correct / n, loss=mean)


def run(args, rank, world, device):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if device.type == "npu":
        torch.npu.manual_seed(args.seed)
    storage = device if args.residency == "device" else torch.device("cpu")
    tables = Tables(args)
    train, n = tables.split("train", rank, world, storage)
    year_weights = None
    if args.recent_half_life > 0:
        from year_weights import rank_train_weights
        weights = rank_train_weights(args.year_cache, args.data / "train.npy", rank, world,
                                     half_life=args.recent_half_life, floor=args.recent_floor)
        year_weights = torch.from_numpy(weights).to(storage)
    valid = None if args.bench_steps else tables.split("valid", rank, world, storage)
    keys = ("width", "depth", "heads", "groups", "num_freq", "order", "dropout", "kan_layers", "k",
            "ff_multiplier", "bank_init", "view_norm", "group_encoders", "pool_views")
    args.graph_roles = tables.graph_roles
    args.label_input = tables.label_terms is not None
    args.temporal_prior = args.prior_strength > 0
    keys = (*keys, "graph_roles", "label_input", "temporal_prior")
    model = ScaledNoFo(**{key: getattr(args, key) for key in keys}).to(device)
    if args.temporal_prior:
        from temporal_prior import train_prior_bias
        bias, _ = train_prior_bias(args.data, args.year_cache,
                                   recent_half_life=args.recent_half_life, label_smoothing=args.label_smoothing,
                                   recent_floor=args.recent_floor)
        model.prior_bias.copy_(torch.as_tensor(bias, device=device) * args.prior_strength)
    net = model if world == 1 else DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "npu" else None, broadcast_buffers=False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.decay)
    torch.manual_seed(args.seed + rank)
    if device.type == "npu":
        torch.npu.manual_seed(args.seed + rank)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        cfg = dict(vars(args), world_size=world, train_nodes=n,
                   parameters=sum(p.numel() for p in model.parameters()),
                   architecture="ScaledNoFo", optimizer="AdamW")
        write_json(args.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()})

    def log(obj):
        if rank == 0:
            line = json.dumps(obj, allow_nan=False)
            print(line, flush=True)
            with (args.out / "events.jsonl").open("a", encoding="utf8") as f:
                f.write(line + "\n")

    print(json.dumps(dict(event="worker_ready", rank=rank, world_size=world, host=socket.gethostname(),
                          device=str(device), train_rows=len(train[2]))), flush=True)
    sizes = np.diff([n * r // world for r in range(world + 1)])
    steps = min(int(sizes.min()), math.ceil(int(sizes.max()) / args.batch_size))
    boundaries = np.arange(steps + 1)[:, None] * sizes[None, :] // steps
    batch_sizes = np.diff(boundaries.sum(axis=1))
    epochs = math.ceil((args.bench_steps + args.warmup_steps) / steps) if args.bench_steps else args.epochs
    best_hits, best_epoch, best_state = -1, 0, None
    updates = measured_nodes = 0
    for epoch in range(1, epochs + 1):
        lr = args.lr
        if args.lr_schedule == "cosine":
            if epoch <= args.warmup_epochs:
                lr *= epoch / args.warmup_epochs
            else:
                phase = (epoch - args.warmup_epochs - 1) / max(1, args.epochs - args.warmup_epochs - 1)
                lr *= 0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2
            for group in opt.param_groups:
                group["lr"] = lr
        net.train()
        sync(device)
        epoch_start = time.perf_counter()
        rng = np.random.default_rng([args.seed, epoch, rank])
        perm = torch.from_numpy(rng.permutation(len(train[2]))).to(storage)
        sum_loss = torch.zeros((), device=device)
        for step in range(steps):
            if args.bench_steps and updates == args.warmup_steps:
                if world > 1:
                    dist.barrier()
                sync(device)
                bench_start = time.perf_counter()
                wall_start = time.time()
            indices = perm[boundaries[step, rank]:boundaries[step + 1, rank]]
            x, terms, labels, *label_terms = [t.index_select(0, indices).to(device) for t in train]
            opt.zero_grad(set_to_none=True)
            with autocast(args, device):
                logits = net(x, terms, *label_terms).float()
            if year_weights is None:
                loss = F.cross_entropy(logits, labels, reduction="sum", label_smoothing=args.label_smoothing)
            else:
                per_node = F.cross_entropy(logits, labels, reduction="none", label_smoothing=args.label_smoothing)
                loss = (per_node * year_weights.index_select(0, indices).to(device)).sum()
            (loss * (world / int(batch_sizes[step]))).backward()
            opt.step()
            sum_loss += loss.detach()
            if args.bench_steps and updates >= args.warmup_steps:
                measured_nodes += int(batch_sizes[step])
            updates += 1
            if args.bench_steps and updates == args.warmup_steps + args.bench_steps:
                seconds = elapsed(bench_start, device)
                wall_end = time.time()
                if not math.isfinite(global_sum(sum_loss).item()):
                    raise RuntimeError("Nonfinite benchmark loss")
                result = dict(event="benchmark", warmup_steps=args.warmup_steps, measured_steps=args.bench_steps,
                              measured_start_unix=wall_start, measured_end_unix=wall_end,
                              measured_nodes=measured_nodes, seconds=seconds, train_nodes_per_second=measured_nodes/seconds)
                if device.type == "npu":
                    result["rank0_peak_allocated_bytes"] = torch.npu.max_memory_allocated(device)
                log(result)
                if rank == 0:
                    write_json(args.out / "result.json", result)
                return
        seconds = elapsed(epoch_start, device)
        mean = global_sum(sum_loss).item() / n
        if not math.isfinite(mean):
            raise RuntimeError("Nonfinite training loss")
        if args.bench_steps:
            continue
        val = evaluate(model, valid, args, device)
        if val["hits"] > best_hits:
            best_hits, best_epoch, best_valid = val["hits"], epoch, val
            if rank == 0 or not args.skip_test:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if rank == 0:
                tmp = args.out / "best.pt.tmp"
                torch.save(dict(state=best_state, epoch=epoch, valid=val, model={k: getattr(args, k) for k in keys}), tmp)
                tmp.replace(args.out / "best.pt")
        log(dict(event="epoch", epoch=epoch, lr=lr, train_items=n, optimizer_steps=steps, train_loss=mean, valid=val,
                 best_epoch=best_epoch, train_seconds=seconds, train_nodes_per_second=n/seconds))
        if args.patience and epoch - best_epoch >= args.patience:
            break
    result = dict(event="result", best_epoch=best_epoch, stop_epoch=epoch, valid=best_valid)
    if not args.skip_test:
        model.load_state_dict(best_state)
        test = tables.split("test", rank, world, storage)
        result["test"] = evaluate(model, test, args, device)
    log(result)
    if rank == 0:
        write_json(args.out / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "terms-cache"):
        p.add_argument("--" + key, type=Path, required=key != "terms-cache")
    p.add_argument("--label-cache", type=Path)
    p.add_argument("--symmetric-companion", type=Path)
    for key, default in (("width", 256), ("depth", 2), ("groups", 8), ("num-freq", 16), ("heads", 4),
                         ("kan-layers", 1), ("k", 4), ("ff-multiplier", 2), ("order", 2), ("batch-size", 512),
                         ("eval-block", 1024), ("epochs", 1000), ("patience", 40), ("seed", 42),
                         ("bench-steps", 0), ("warmup-steps", 5)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--decay", type=float, default=.0002)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--year-cache", type=Path)
    p.add_argument("--recent-half-life", type=float, default=0.)
    p.add_argument("--recent-floor", type=float, default=.5)
    p.add_argument("--prior-strength", type=float, default=0.)
    p.add_argument("--dropout", type=float, default=.3)
    p.add_argument("--bank-init", choices=("random", "diffusion"), default="random")
    p.add_argument("--view-norm", action="store_true")
    p.add_argument("--group-encoders", action="store_true")
    p.add_argument("--pool-views", action="store_true")
    p.add_argument("--residency", choices=("device", "host"), default="device")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--backend", choices=("hccl", "gloo"), default="hccl")
    p.add_argument("--skip-test", action="store_true")
    a = p.parse_args()
    if (min(a.epochs, a.batch_size, a.eval_block) < 1 or min(a.patience,a.bench_steps,a.warmup_steps,a.seed)<0
            or not 0 < a.lr < math.inf or not 0 <= a.decay < math.inf or not 0 <= a.label_smoothing < 1
            or not 0 <= a.warmup_epochs < a.epochs or (a.warmup_epochs and a.lr_schedule != "cosine")
            or not 0 <= a.recent_half_life < math.inf or not 0 < a.recent_floor <= 1 or not 0 <= a.prior_strength <= 1
            or bool(a.year_cache) != bool(a.recent_half_life or a.prior_strength)):
        p.error("Invalid optimization, sampling or benchmark settings")
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if a.backend == "hccl":
        import torch_npu
        device = torch.device("npu", int(os.getenv("LOCAL_RANK", 0)))
        torch.npu.set_device(device)
    if world > 1:
        dist.init_process_group(a.backend, timeout=timedelta(minutes=15))
    try:
        run(a, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
