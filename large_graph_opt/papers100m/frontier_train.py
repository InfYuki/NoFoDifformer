"""Paired architecture experiments on the official ogbn-papers100M time split."""
import argparse
from datetime import timedelta
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from extreme_train import log, model_config, restore_selected as broadcast_selected, train_step
from scaled_train import Tables, elapsed, evaluate, global_sum, sync, write_json
from temporal_prior import train_prior_bias
from year_weights import rank_train_weights
from frontier_model import FrontierNoFo
from frontier_inputs import ArticleInput, TextTables


@torch.no_grad()
def restore_selected(model, args, rank, world, epoch):
    # The pretrained encoder can have strided parameters. For the single-host
    # text jobs all ranks share one file, so HCCL need not broadcast its views.
    if args.language_model == "scibert":
        if world != int(os.environ["LOCAL_WORLD_SIZE"]):
            raise ValueError("SciBERT restoration requires one shared checkpoint directory")
        broadcast_selected(model, args, 0, 1, epoch)
    else:
        broadcast_selected(model, args, rank, world, epoch)


def checkpoint(net, args, epoch, valid):
    state = {key: tensor.detach().cpu() for key, tensor in net.state_dict().items()}
    tmp = args.out / "best.pt.tmp"
    torch.save(dict(state=state, epoch=epoch, valid=valid,
                    model=dict(model_config(args), recipe=args.recipe, language_model=args.language_model,
                               text_scale=args.text_scale, text_dropout=args.text_dropout)), tmp)
    tmp.replace(args.out / "best.pt")


def run(args, device, rank, world):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.npu.manual_seed(args.seed)
    tables = TextTables(args) if args.text_cache else Tables(args)
    args.graph_roles = tables.graph_roles
    args.temporal_prior = args.prior_strength > 0
    args.label_input = tables.label_terms is not None
    with torch.device(device):
        model = FrontierNoFo(**model_config(args), recipe=args.recipe,
                             checkpoint_blocks=args.activation_checkpointing)
    if args.text_cache:
        model.raw_encoder = ArticleInput(model.raw_encoder, args)
    model.to(device)
    if args.temporal_prior:
        bias, _ = train_prior_bias(args.data, args.year_cache, recent_half_life=args.recent_half_life,
                                   label_smoothing=args.label_smoothing, recent_floor=args.recent_floor)
        model.prior_bias.copy_(torch.as_tensor(bias, device=device) * args.prior_strength)
    train, n = tables.split("train", rank, world, device)
    valid = tables.split("valid", rank, world, device)
    if n != 1207179 or valid[1] != 125265:
        raise ValueError("Unexpected split sizes")
    weights = torch.from_numpy(rank_train_weights(
        args.year_cache, args.data / "train.npy", rank, world,
        half_life=args.recent_half_life, floor=args.recent_floor)).to(device)
    net = DistributedDataParallel(model, device_ids=[device.index],
                                  gradient_as_bucket_view=True, broadcast_buffers=False)
    kwargs = dict(lr=args.lr, weight_decay=args.decay, foreach=False)
    parameters = list(model.parameters())
    if args.text_cache:
        language_params = list(model.raw_encoder.text.parameters())
        encoded = {id(p) for p in language_params}
        parameters = [dict(params=[p for p in parameters if id(p) not in encoded], peak=args.lr),
                      dict(params=language_params, peak=args.text_lr)]
    if args.shard_optimizer:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(parameters, optimizer_class=torch.optim.AdamW, **kwargs)
    else:
        opt = torch.optim.AdamW(parameters, **kwargs)
    torch.manual_seed(args.seed + rank)
    torch.npu.manual_seed(args.seed + rank)
    sizes = np.diff([n * r // world for r in range(world + 1)])
    steps = math.ceil(int(sizes.max()) / args.batch_size)
    boundaries = np.arange(steps + 1)[:, None] * sizes[None, :] // steps
    counts = np.diff(boundaries, axis=0)
    if counts.min() < args.accum_steps:
        raise ValueError("Too many microbatches")
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        cfg = dict(vars(args), world_size=world, train_nodes=n, parameters=sum(p.numel() for p in model.parameters()),
                   architecture=type(model).__name__, optimizer=type(opt).__name__,
                   min_global_batch=int(counts.sum(1).min()), max_global_batch=int(counts.sum(1).max()))
        write_json(args.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()})
    best, chosen = None, 0
    for epoch in range(1, args.epochs + 1):
        phase = (epoch - args.warmup_epochs - 1) / (args.epochs - args.warmup_epochs - 1)
        factor = (epoch / args.warmup_epochs if epoch <= args.warmup_epochs
                  else 0.05 + 0.95 * (1 + math.cos(math.pi * phase)) / 2)
        for group in opt.param_groups:
            group["lr"] = group.get("peak", args.lr) * factor
        net.train()
        sync(device)
        start = time.perf_counter()
        rng = np.random.default_rng([args.seed, epoch, rank])
        perm = torch.from_numpy(rng.permutation(len(train[2]))).to(device)
        total = torch.zeros((), device=device)
        for step, size in enumerate(counts.sum(1)):
            indices = perm[boundaries[step, rank]:boundaries[step + 1, rank]]
            total += train_step(net, opt, train, weights, indices, args.accum_steps, int(size), world, device, args)
        seconds = elapsed(start, device)
        loss = global_sum(total).item() / n
        if not math.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        val = evaluate(model, valid, args, device)
        if best is None or val["hits"] > best["hits"]:
            best, chosen = val, epoch
            if rank == 0:
                checkpoint(model, args, epoch, val)
            dist.barrier()
        log(args, rank, dict(event="epoch", epoch=epoch, lr=args.lr * factor, train_items=n,
                             optimizer_steps=steps, train_loss=loss, valid=val, best_epoch=chosen,
                             train_seconds=seconds, train_nodes_per_second=n / seconds))
        if epoch - chosen >= args.patience:
            break
    del opt, net, train, weights
    model.zero_grad(set_to_none=True)
    restore_selected(model, args, rank, world, chosen)
    checked = evaluate(model, valid, args, device)
    if best["hits"] != checked["hits"]:
        raise RuntimeError("Restored checkpoint disagrees with validation")
    result = dict(event="result", valid=best, restored_valid=checked, best_epoch=chosen, stop_epoch=epoch)
    if not args.skip_test:
        test = tables.split("test", rank, world, device)
        if test[1] != 214338:
            raise ValueError("Unexpected test count")
        result["test"] = evaluate(model, test, args, device)
    peak = torch.tensor(torch.npu.max_memory_allocated(device), device=device, dtype=torch.int64)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    result["peak_allocated_bytes"] = int(peak.item())
    log(args, rank, result)
    if rank == 0:
        write_json(args.out / "result.json", result)


def main():
    import torch_npu
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recipe", choices=("base", "spectral", "llm", "joint"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--formal", action="store_true")
    p.add_argument("--text-cache")
    p.add_argument("--language-model", choices=("wordpiece", "scibert"))
    p.add_argument("--text-lr", type=float, default=0.00002)
    p.add_argument("--text-dropout", type=float, default=0.15)
    p.add_argument("--text-scale", type=float, default=0.5)
    p.add_argument("--text-checkpointing", action="store_true")
    for name, value in (("width", 384), ("depth", 3), ("groups", 8), ("num-freq", 32),
                        ("channel-blocks", 8), ("batch-size", 256), ("accum-steps", 1),
                        ("epochs", 64), ("patience", 16), ("warmup-epochs", 3), ("k", 4),
                        ("order", 12), ("kan-layers", 1)):
        p.add_argument("--" + name, type=int, default=value)
    for name, value in (("lr", .0002), ("decay", .0002), ("dropout", .3), ("recent-half-life", 4.),
                        ("recent-floor", .25), ("prior-strength", 1.), ("label-smoothing", 0.)):
        p.add_argument("--" + name, type=float, default=value)
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--shard-optimizer", action="store_true")
    a = p.parse_args()
    if bool(a.text_cache) != bool(a.language_model):
        p.error("Supply a text encoder and its cache together")
    if a.seed not in ((0, 1, 2) if a.formal else (41, 43)):
        p.error("Use 41/43 for development and 0/1/2 for a locked formal recipe")
    if (a.width % 64 or not 0 < a.warmup_epochs < a.epochs - 1 or not 0 < a.patience
            or not 0 < a.accum_steps <= a.batch_size or a.order > 12):
        p.error("Invalid width, schedule, spectral order or batch size")
    a.data = a.root / "papers100m_cheb2"
    a.terms_cache = a.root / "papers100m_selected_cheb12"
    a.label_cache = a.root / "papers100m_label_loo2"
    a.year_cache = a.root / "papers100m_train_year" / "years.npy"
    if not a.year_cache.is_file():
        a.year_cache = a.year_cache.with_name("train_years.npz")
    a.heads, a.ff_multiplier = a.width // 64, 2
    a.precision, a.lr_schedule, a.residency = "bf16", "cosine", "device"
    a.group_encoders, a.view_norm, a.pool_views = True, True, False
    a.bank_init = "diffusion" if a.recipe in ("spectral", "joint") else "random"
    a.backend, a.bench_steps = "hccl", 0
    a.eval_block, a.skip_test = a.batch_size // a.accum_steps, not a.formal
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group(a.backend, timeout=timedelta(minutes=15))
    try:
        run(a, device, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
