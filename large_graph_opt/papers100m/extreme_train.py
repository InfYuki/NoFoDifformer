"""Large-capacity NoFo training on the official papers100M splits."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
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

from extreme_model import ExtremeNoFo
from scaled_train import Tables, autocast, elapsed, evaluate, global_sum, sync, write_json


MODEL_KEYS = ("width", "depth", "heads", "groups", "num_freq", "order", "dropout", "kan_layers",
              "k", "ff_multiplier", "bank_init", "view_norm", "group_encoders", "pool_views",
              "graph_roles", "label_input", "temporal_prior", "channel_blocks")


def model_config(args):
    return {key: getattr(args, key) for key in MODEL_KEYS}


def log(args, rank, event):
    if rank == 0:
        line = json.dumps(event, allow_nan=False)
        print(line, flush=True)
        with (args.out / "events.jsonl").open("a", encoding="utf8") as stream:
            stream.write(line + "\n")


def train_step(net, opt, train, weights, indices, chunks, global_size, world, device, args):
    """Sync the accumulated gradient once, weighted by the actual global sample count."""
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for micro, local_indices in enumerate(indices.tensor_split(chunks)):
        sync_grad = world == 1 or micro + 1 == chunks
        with nullcontext() if sync_grad else net.no_sync():
            x, terms, y, *labels = (v.index_select(0, local_indices).to(device) for v in train)
            with autocast(args, device):
                logits = net(x, terms, *labels).float()
            losses = F.cross_entropy(logits, y, reduction="none", label_smoothing=args.label_smoothing)
            if weights is not None:
                losses = losses * weights.index_select(0, local_indices).to(device)
            loss = losses.sum()
            (loss * (world / global_size)).backward()
            total += loss.detach()
    opt.step()
    return total


def save_selected(model, args, epoch, valid):
    tmp = args.out / "best.pt.tmp"
    state = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
    torch.save(dict(state=state, epoch=epoch, valid=valid, model=model_config(args)), tmp)
    tmp.replace(args.out / "best.pt")


@torch.no_grad()
def restore_selected(model, args, rank, world, epoch):
    if rank == 0:
        checkpoint = torch.load(str(args.out / "best.pt"), map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["epoch"] != epoch:
            raise ValueError("Checkpoint epoch differs from validation selection")
        model.load_state_dict(checkpoint["state"])
        del checkpoint
    if world > 1:
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)


def run(args, rank, world, device):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if device.type == "npu":
        torch.npu.manual_seed(args.seed)
    tables = Tables(args)
    args.graph_roles = tables.graph_roles
    args.label_input = tables.label_terms is not None
    args.temporal_prior = args.prior_strength > 0
    with torch.device(device):
        model = ExtremeNoFo(**model_config(args), checkpoint_blocks=args.activation_checkpointing)
    model = model.to(device)

    if args.temporal_prior:
        from temporal_prior import train_prior_bias
        bias, _ = train_prior_bias(args.data, args.year_cache, recent_half_life=args.recent_half_life,
                                   label_smoothing=args.label_smoothing, recent_floor=args.recent_floor)
        model.prior_bias.copy_(torch.as_tensor(bias, device=device) * args.prior_strength)
    storage = device if args.residency == "device" else torch.device("cpu")
    train, n = tables.split("train", rank, world, storage)
    weights = None
    if args.recent_half_life > 0:
        from year_weights import rank_train_weights
        array = rank_train_weights(args.year_cache, args.data / "train.npy", rank, world,
                                   half_life=args.recent_half_life, floor=args.recent_floor)
        weights = torch.from_numpy(array).to(storage)
    valid = None if args.bench_steps else tables.split("valid", rank, world, storage)
    net = model if world == 1 else DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "npu" else None,
        gradient_as_bucket_view=True, broadcast_buffers=False)
    optim_params = dict(lr=args.lr, weight_decay=args.decay, foreach=False)
    if args.shard_optimizer and world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.AdamW, **optim_params)
    else:
        opt = torch.optim.AdamW(model.parameters(), **optim_params)
    torch.manual_seed(args.seed + rank)
    if device.type == "npu":
        torch.npu.manual_seed(args.seed + rank)
    sizes = np.diff([n * r // world for r in range(world + 1)])
    steps = min(int(sizes.min()), math.ceil(int(sizes.max()) / args.batch_size))
    boundaries = np.arange(steps + 1)[:, None] * sizes[None, :] // steps
    counts = np.diff(boundaries, axis=0)
    global_sizes = counts.sum(axis=1)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        cfg = dict(vars(args), world_size=world, train_nodes=n, parameters=sum(p.numel() for p in model.parameters()),
                   architecture="ExtremeNoFo", optimizer=type(opt).__name__,
                   max_global_batch=int(global_sizes.max()), min_global_batch=int(global_sizes.min()))
        write_json(args.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()})
    print(json.dumps(dict(event="worker_ready", rank=rank, world_size=world, host=socket.gethostname(),
                          device=str(device), train_rows=len(train[2]))), flush=True)
    epochs = math.ceil((args.warmup_steps + args.bench_steps) / steps) if args.bench_steps else args.epochs
    updates = measured = best_epoch = 0
    best_valid = None
    for epoch in range(1, epochs + 1):
        lr = args.lr
        if args.lr_schedule == "cosine":
            if epoch <= args.warmup_epochs:
                lr *= epoch / args.warmup_epochs
            else:
                phase = (epoch - args.warmup_epochs - 1) / max(1, args.epochs - args.warmup_epochs - 1)
                lr *= .05 + .95 * (1 + math.cos(math.pi * phase)) / 2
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
                bench_start, wall_start = time.perf_counter(), time.time()
            indices = perm[boundaries[step, rank]:boundaries[step + 1, rank]]
            chunks = min(args.accum_steps, int(counts[step].min()))
            global_size = int(global_sizes[step])
            sum_loss += train_step(net, opt, train, weights, indices, chunks, global_size, world, device, args)
            if args.bench_steps and updates >= args.warmup_steps:
                measured += global_size
            updates += 1
            if args.bench_steps and updates == args.bench_steps + args.warmup_steps:
                seconds = elapsed(bench_start, device)
                if not math.isfinite(global_sum(sum_loss).item()):
                    raise RuntimeError("Nonfinite benchmark loss")
                result = dict(event="benchmark", warmup_steps=args.warmup_steps, measured_steps=args.bench_steps,
                              measured_start_unix=wall_start, measured_end_unix=time.time(), measured_nodes=measured,
                              seconds=seconds, train_nodes_per_second=measured / seconds)
                if device.type == "npu":
                    result["rank0_peak_allocated_bytes"] = torch.npu.max_memory_allocated(device)
                log(args, rank, result)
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
        if best_valid is None or val["hits"] > best_valid["hits"]:
            best_valid, best_epoch = val, epoch
            if rank == 0:
                save_selected(model, args, epoch, val)
            if world > 1:
                dist.barrier()
        log(args, rank, dict(event="epoch", epoch=epoch, lr=lr, train_items=n, optimizer_steps=steps,
                             train_loss=mean, valid=val, best_epoch=best_epoch, train_seconds=seconds,
                             train_nodes_per_second=n / seconds))
        if args.patience and epoch - best_epoch >= args.patience:
            break
    result = dict(event="result", best_epoch=best_epoch, stop_epoch=epoch, valid=best_valid)
    if not args.skip_test:
        del train, weights, opt, net, perm
        model.zero_grad(set_to_none=True)
        restore_selected(model, args, rank, world, best_epoch)
        checked = evaluate(model, valid, args, device)
        if checked["hits"] != best_valid["hits"]:
            raise RuntimeError("Restored validation hits differ from selected checkpoint")
        result["restored_valid"] = checked
        del valid
        test = tables.split("test", rank, world, storage)
        result["test"] = evaluate(model, test, args, device)
    log(args, rank, result)
    if rank == 0:
        write_json(args.out / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "terms-cache"):
        p.add_argument("--" + key, type=Path, default=None)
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
    p.add_argument("--accum-steps", type=int, default=1,
                   help="Microbatches per update; --batch-size is the effective per-rank update size")
    p.add_argument("--channel-blocks", type=int, default=8)
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--shard-optimizer", action="store_true", help="Shard AdamW states across distributed ranks")
    p.add_argument("--count-only", action="store_true", help="Count parameters on meta without reading the dataset")
    p.add_argument("--graph-roles", type=int, choices=(1, 2, 3), default=1, help="Model roles for --count-only")
    p.add_argument("--label-input", action="store_true", help="Include the label encoder for --count-only")
    a = p.parse_args()
    if a.count_only:
        a.temporal_prior = a.prior_strength > 0
        with torch.device("meta"):
            model = ExtremeNoFo(**model_config(a))
        print(json.dumps(dict(parameters=sum(p.numel() for p in model.parameters()), model=model_config(a))))
        return
    if a.data is None or a.out is None:
        p.error("--data and --out are required for training")
    if (min(a.epochs, a.batch_size, a.eval_block, a.accum_steps, a.channel_blocks) < 1 or min(a.patience,a.bench_steps,a.warmup_steps,a.seed)<0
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
