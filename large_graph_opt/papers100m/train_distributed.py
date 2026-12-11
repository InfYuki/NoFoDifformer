"""Train a one-layer grouped Gauss-Chebyshev NoFoDifformer on row-sharded papers100M.

Launch with torchrun. Every host has the same global-order .npy files. A full epoch
permutes every rank's disjoint row range once. The only sampled graph operator is
the attention moment; each spectral row already includes the full graph recurrence.
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_reduce as differentiable_sum
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model_DTGFKAN import GrokFormer_KAN


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def reduce(tensor):
    if world() > 1:
        dist.all_reduce(tensor)
    return tensor


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def init_linear(module):
    if isinstance(module, torch.nn.Linear):
        torch.nn.init.normal_(module.weight, std=.01)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


def build(args, device):
    net = GrokFormer_KAN(nclass=172, nfeat=128, nlayer=1, hidden_dim=args.width,
                         dim=16, nheads=1, k=4, num_layers=1, num_freq=12,
                         norm="layer", tran_dropout=args.dropout)
    net.apply(init_linear)
    net.linear_encoder = torch.nn.Linear(128, args.width)
    net.linear_encoder.apply(init_linear)
    net.alpha.weight = torch.nn.Parameter(net.alpha.weight.detach().repeat(args.spectral_groups, 1))
    net.alpha.out_features = args.spectral_groups
    net.to(device)
    if world() > 1:
        for param in net.parameters():
            dist.broadcast(param.detach(), 0)
    return net


def quadrature(args, device):
    theta = (torch.arange(args.quadrature, dtype=torch.float64) + .5) * (math.pi / args.quadrature)
    transform = (torch.arange(args.order + 1)[:, None] * theta).cos() * (2 / args.quadrature)
    transform[0] *= .5
    return ((1 + theta.cos()) / 2).float().to(device), transform.float().to(device)


def coefficients(net, grid):
    points, transform = grid
    return (transform @ net.alpha(torch.cat(net.eig_encoder(points), dim=1))).T.contiguous()


def filter_rows(net, coeff, terms):
    # Grouped filter in mag_paper/grouped_train.py. The last channel propagates
    # the affine encoder's bias with exactly the same polynomial as its features.
    weighted = torch.matmul(coeff, terms.float())
    groups, width = coeff.size(0), net.linear_encoder.out_features
    weights = net.linear_encoder.weight.reshape(groups, width // groups, -1)
    bias = net.linear_encoder.bias.reshape(1, groups, width // groups)
    channels = torch.bmm(weighted[:, :, :-1].transpose(0, 1).contiguous(),
                         weights.transpose(1, 2).contiguous()).transpose(0, 1)
    return (channels + weighted[:, :, -1:] * bias).reshape(len(terms), width)


def tensor(array, device):
    if isinstance(array, torch.Tensor):
        return array.to(device)
    return torch.from_numpy(np.array(array, order="C", copy=True)).to(device)


class Data:
    def __init__(self, args, device):
        self.path, self.device, self.order = args.data, device, args.order
        self.x, self.bank = [np.load(args.data / f, mmap_mode="r") for f in ("x.npy", "cheb.npy")]
        self.n = len(self.x)
        if (self.x.shape != (self.n, 128) or self.x.dtype != np.float32
                or self.bank.ndim != 3 or self.bank.shape[::2] != (self.n, 129)
                or self.bank.shape[1] <= self.order or self.bank.dtype != np.float16):
            raise ValueError("Expected FP32 x[N,128], FP16 cheb[N,>=order+1,129]")
        self.start, self.end = (self.n * r // world() for r in (rank(), rank() + 1))
        if self.n < world():
            raise ValueError("Every rank requires at least one node")
        self.local_x = self.x[self.start:self.end]
        self.resident_bank = None
        if getattr(args, "resident_shard", False):
            self.local_x = tensor(self.local_x, device)
            self.resident_bank = tensor(self.bank[self.start:self.end, :self.order + 1], device)
        elif args.cache_x:
            self.local_x = np.array(self.local_x)

    def split(self, name):
        ids, y = (np.load(self.path / (k + ".npy")).reshape(-1) for k in (name, "y_" + name))
        if (len(y) != len(ids) or not len(ids) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= self.n):
            raise ValueError("Invalid split IDs: " + name)
        keep = (ids >= self.start) & (ids < self.end)
        rows, labels = ids[keep], y[keep]
        order = np.argsort(rows)
        rows, labels = rows[order], labels[order]
        if (np.any(rows[1:] == rows[:-1]) or not np.isfinite(labels).all()
                or np.any(labels != labels.astype(np.int64)) or np.any((labels < 0) | (labels >= 172))):
            raise ValueError("Duplicate IDs or invalid labels: " + name)
        return rows, labels.astype(np.int64), len(ids)

    def features(self, rows):
        if self.resident_bank is not None:
            return self.local_x.index_select(0, tensor(rows - self.start, self.device))
        return tensor(self.local_x[rows - self.start], self.device)

    def terms(self, rows):
        if self.resident_bank is not None:
            return self.resident_bank.index_select(0, tensor(rows - self.start, self.device))
        return tensor(self.bank[rows, :self.order + 1], self.device)


def moments(net, hidden):
    attention = net.mha
    z = net.mha_norm(hidden)
    value = attention.linear_v(z)
    return torch.stack([key(z).T @ value for key in (attention.linear_k1, attention.linear_k2)])


def classify(net, hidden, filtered, global_moments):
    # All operations after Q(K^T V) are row-wise. Retain the original query,
    # differential attention, gate, residual, FFN and classifier via its modules.
    supplied = iter(global_moments.unbind())
    handle = net.mha.att_dropout.register_forward_hook(lambda module, inputs, output: next(supplied))
    try:
        h = net.transformer_encoder(hidden, net.prop_dropout(filtered), 0)
    finally:
        handle.remove()
    return net.classify(net.feat_dp2(h))


def sync_gradients(net):
    if world() == 1:
        return
    active = [p.grad for p in net.parameters() if p.grad is not None]
    packed = reduce(torch.cat([g.reshape(-1) for g in active]))
    offset = 0
    for g in active:
        g.copy_(packed[offset:offset + g.numel()].view_as(g))
        offset += g.numel()


def fit_epoch(net, data, train, grid, optim, args, epoch, log):
    net.train()
    ids, y, train_count = train
    rng = np.random.default_rng([args.seed, epoch, rank()])
    count = data.end - data.start
    perm = rng.permutation(count).astype(np.int32)
    # Keep at least one key per rank even for one-row batches and uneven shards.
    steps = min(data.n // world(), math.ceil(math.ceil(data.n / world()) / args.batch_size))
    limit = min(steps, args.steps_per_epoch or steps)
    local_loss = torch.zeros((), device=data.device)
    seen = visited = updates = 0
    first_gradient = None
    for step in range(limit):
        rows = perm[step * count // steps:(step + 1) * count // steps].astype(np.int64) + data.start
        rows.sort()
        pos = ids.searchsorted(rows)
        eligible = pos < len(ids)
        eligible[eligible] = ids[pos[eligible]] == rows[eligible]
        qidx = np.flatnonzero(eligible)
        batch_count = reduce(torch.tensor([len(qidx), len(rows)], device=data.device, dtype=torch.int64))
        supervised, sampled = batch_count.tolist()
        visited += len(rows)
        if not supervised:
            continue
        optim.zero_grad(set_to_none=True)
        hidden = net.linear_encoder(data.features(rows))
        # Within each stratum the batch is a uniform sample without replacement.
        # Stratum-specific N_r/B_r weighting accounts for unequal rank sizes.
        local = moments(net, hidden) * (count / len(rows))
        moment = differentiable_sum(local.contiguous()) if world() > 1 else local
        if args.dropout:
            mask = F.dropout(torch.ones_like(moment), p=args.dropout)
            if world() > 1:
                dist.broadcast(mask, 0)
            moment = moment * mask
        # Empty-label ranks still participate in moment adjoints and all parameter
        # reductions. A zero-weight dummy query has no effect on the objective.
        select = qidx if len(qidx) else np.array([0])
        q = hidden.index_select(0, tensor(select, data.device))
        filtered = filter_rows(net, coefficients(net, grid), data.terms(rows[select]))
        out = classify(net, q, filtered, moment)
        loss = (F.cross_entropy(out, tensor(y[pos[qidx]], data.device), reduction="sum")
                if len(qidx) else out.sum() * 0)
        (loss / supervised).backward()
        sync_gradients(net)
        if first_gradient is None:
            first_gradient = net.eig_encoder.freq_deltas_layers[0].grad.norm().item()
            if not math.isfinite(first_gradient):
                raise FloatingPointError("Nonfinite spectral gradient")
        optim.step()
        local_loss += loss.detach()
        seen += len(qidx)
        updates += 1
        if step == 0 or (step + 1) % args.log_every == 0:
            log(dict(event="step", epoch=epoch, step=step + 1, total_steps=limit,
                     sampled=sampled, supervised=supervised))
    total, entities = reduce(torch.tensor([seen, visited], dtype=torch.int64, device=data.device)).tolist()
    if not total or (limit == steps and (entities != data.n or total != train_count)):
        raise ValueError(f"Invalid epoch coverage: entities={entities}, supervised={total}")
    loss = reduce(local_loss).item() / total
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    return dict(train_loss=loss, train_items=total, entities_visited=entities, full_epoch=limit == steps,
                optimizer_steps=updates, first_step_frequency_gradient_norm=first_gradient)


@torch.no_grad()
def evaluate(net, data, split, grid, args):
    net.eval()
    local = torch.zeros(2, args.width, args.width, device=data.device)
    for start in range(0, data.end - data.start, args.eval_block):
        x = tensor(data.local_x[start:start + args.eval_block], data.device)
        local += moments(net, net.linear_encoder(x))
    full = reduce(local)
    ids, y, expected = split
    coeff = coefficients(net, grid)
    loss = torch.zeros((), device=data.device)
    hits = torch.zeros((), dtype=torch.int64, device=data.device)
    for start in range(0, len(ids), args.eval_block):
        rows = ids[start:start + args.eval_block]
        labels = tensor(y[start:start + len(rows)], data.device)
        out = classify(net, net.linear_encoder(data.features(rows)), filter_rows(net, coeff, data.terms(rows)), full)
        hits += out.argmax(1).eq(labels).sum()
        loss += F.cross_entropy(out, labels, reduction="sum")
    count = reduce(torch.tensor(len(ids), dtype=torch.int64, device=data.device)).item()
    total_hits = reduce(hits).item()
    avg_loss = reduce(loss).item() / count
    if count != expected or not math.isfinite(avg_loss):
        raise ValueError("Incomplete or nonfinite full-graph evaluation")
    return dict(count=count, hits=total_hits, accuracy=total_hits / count, loss=avg_loss)


def run(args, device):
    torch.set_num_threads(1)
    print(json.dumps(dict(event="worker_ready", host=socket.gethostname(), rank=rank(),
                          world_size=world(), device=str(device), backend=args.backend)), flush=True)
    torch.manual_seed(args.seed)
    if device.type == "npu":
        torch.npu.manual_seed(args.seed)
    data = Data(args, device)
    train, valid = (data.split(name) for name in ("train", "valid"))
    net = build(args, device)
    grid = quadrature(args, device)
    optim = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.decay)
    torch.manual_seed(args.seed + rank())
    if device.type == "npu":
        torch.npu.manual_seed(args.seed + rank())
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(world_size=world(), nodes=data.n, classes=172, half_lambda=True, depth=1, k=4, num_freq=12,
               train_sampling="Disjoint contiguous rank strata, independent uniform permutation each epoch",
               attention="Differentiable sum of N_rank/B_rank scaled K^T V; shared moment dropout",
               evaluation="All rows for K^T V followed by official split queries, FP32 with FP16 polynomial bank")
    if rank() == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "config.json", cfg)

    def log(row):
        if rank() == 0:
            line = json.dumps(row, allow_nan=False)
            with (args.out / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            print(line, flush=True)

    best_hits, best_state = -1, None
    stop_reason = "max_epochs"
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        training = fit_epoch(net, data, train, grid, optim, args, epoch, log)
        train_seconds = time.monotonic() - start
        val = evaluate(net, data, valid, grid, args)
        stats = dict(event="epoch", epoch=epoch, **training, valid=val, train_seconds=train_seconds,
                     eval_seconds=time.monotonic() - start - train_seconds)
        if device.type == "npu":
            peak = torch.tensor(torch.npu.max_memory_allocated(device), device=device)
            if world() > 1:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            stats["max_rank_peak_allocated_bytes"] = peak.item()
        if val["hits"] > best_hits:
            best_hits, best_epoch, best_valid = val["hits"], epoch, val
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if rank() == 0:
                tmp = args.out / "best.pt.tmp"
                torch.save(dict(state=best_state, epoch=epoch, config=cfg, valid=val), tmp)
                os.replace(tmp, args.out / "best.pt")
        stale_epochs = epoch - best_epoch
        stats.update(best_epoch=best_epoch, epochs_without_improvement=stale_epochs)
        log(stats)
        if args.patience and stale_epochs >= args.patience:
            stop_reason = "early_stopping"
            break
    result = dict(event="result", best_epoch=best_epoch, valid=best_valid,
                  stop_epoch=epoch, stop_reason=stop_reason, patience=args.patience)
    if not args.skip_test:
        net.load_state_dict(best_state)
        result["test"] = evaluate(net, data, data.split("test"), grid, args)
    if rank() == 0:
        write_json(args.out / "result.json", result)
    log(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key, default in (("width", 320), ("spectral-groups", 8), ("order", 12), ("seed", 42),
                         ("epochs", 1), ("batch-size", 512), ("eval-block", 8192), ("steps-per-epoch", 0),
                         ("log-every", 20), ("quadrature", 256)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--backend", choices=("gloo", "hccl"), default="hccl")
    p.add_argument("--cache-x", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resident-shard", action="store_true",
                   help="Keep this rank's full feature and polynomial shards on its compute device")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--patience", type=int, default=0,
                   help="Stop after this many consecutive epochs without more validation hits (0 disables).")
    p.add_argument("--lr", type=float, default=.0008)
    p.add_argument("--dropout", type=float, default=.4)
    p.add_argument("--decay", type=float, default=.0002)
    args = p.parse_args()
    if (min(args.spectral_groups, args.width, args.epochs, args.batch_size, args.eval_block, args.log_every) < 1
            or args.width % args.spectral_groups or args.order < 0 or args.order >= args.quadrature
            or args.steps_per_epoch < 0 or args.patience < 0
            or not 0 <= args.dropout < 1 or not 0 < args.lr < math.inf
            or not 0 <= args.decay < math.inf or args.seed < 0):
        p.error("Invalid model, sampling or optimizer settings")
    device = torch.device("cpu")
    if args.backend == "hccl":
        import torch_npu
        device = torch.device("npu", int(os.getenv("LOCAL_RANK", 0)))
        torch.npu.set_device(device)
    if "RANK" in os.environ:
        dist.init_process_group(args.backend, timeout=timedelta(minutes=30))
    try:
        run(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
