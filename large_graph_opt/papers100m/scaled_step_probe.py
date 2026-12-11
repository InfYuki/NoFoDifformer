"""Single-rank FP32/BF16 gradient audit on identical official training examples.

Use a run's config.json. Disable dropout and replay a fixed training batch to
isolate arithmetic differences. Synchronization at each phase changes timing;
use scaled_train.py for throughput and validation accuracy.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scaled_model import ScaledNoFo
from scaled_train import Tables, autocast, sync, write_json


def relative_error(actual, expected):
    error = (actual - expected).norm().item()
    reference = expected.norm().item()
    return error / reference if reference else None


def summarize(actual, expected):
    a, b = actual.flatten(), expected.flatten()
    denom = a.norm().item() * b.norm().item()
    return dict(norm_fp32=b.norm().item(), norm_bf16=a.norm().item(),
                relative_l2=relative_error(a, b),
                cosine=a.dot(b).item() / denom if denom else None,
                nonzero_fp32=b.count_nonzero().item(), nonzero_bf16=a.count_nonzero().item())


def frequencies(model):
    out = []
    for e in model.bank.edges:
        gaps = e.gap_scale * (.05 + F.softplus(e.raw_gaps.float()))
        out.append(e.omega * ((e.offset.float() + gaps.cumsum(-1)) / e.omega).tanh())
    return torch.stack(out)


def train(model, mode, cfg, device, batch, steps):
    cfg = SimpleNamespace(**dict(vars(cfg), precision=mode))
    model.eval()  # Disable stochastic dropout; autograd stays enabled.
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    x, terms, y = batch
    initial = {k: p.detach().cpu().clone() for k,p in model.named_parameters()}
    with torch.no_grad():
        initial_freq = frequencies(model).cpu()
    rows = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        sync(device)
        start = time.perf_counter()
        with autocast(cfg, device):
            logits = model(x, terms).float()
        loss = F.cross_entropy(logits, y)
        sync(device)
        after_forward = time.perf_counter()
        loss.backward()
        sync(device)
        after_backward = time.perf_counter()
        opt.step()
        sync(device)
        after_step = time.perf_counter()
        if step == 0:
            predictions = logits.detach().cpu()
            gradients = {k: p.grad.detach().cpu().clone() for k,p in model.named_parameters()
                         if p.grad is not None}
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        rows.append(dict(step=step+1, fixed_batch_loss=value, forward_ms=(after_forward-start)*1000,
                         backward_ms=(after_backward-after_forward)*1000, adamw_ms=(after_step-after_backward)*1000))
    updates = {k: p.detach().cpu() - initial[k] for k,p in model.named_parameters()}
    with torch.no_grad():
        movement = frequencies(model).cpu() - initial_freq
    return dict(rows=rows, logits=predictions, gradients=gradients, updates=updates, movement=movement)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--steps", type=int, default=4)
    a = p.parse_args()
    if min(a.batch_size, a.steps)<1 or a.out.exists():
        raise ValueError("Require a positive batch/step count and a new output path")
    cfg = SimpleNamespace(**json.loads(a.config.read_text()))
    cfg.data = Path(cfg.data)
    cfg.terms_cache = Path(cfg.terms_cache) if cfg.terms_cache else None
    device = torch.device("cpu")
    if a.device != "cpu":
        import torch_npu
        device = torch.device(a.device)
        torch.npu.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    tab = Tables(cfg)
    ids = np.load(cfg.data / "train.npy", mmap_mode="r").reshape(-1)
    labels = np.load(cfg.data / "y_train.npy", mmap_mode="r").reshape(-1)
    positions = np.random.default_rng(cfg.seed).choice(len(ids), size=a.batch_size, replace=False)
    rows = ids[positions]
    bank_rows = rows if tab.map_ids is None else tab.map_ids.searchsorted(rows)
    if tab.map_ids is not None and not np.array_equal(tab.map_ids[bank_rows], rows):
        raise ValueError("Missing official training node in cache")
    batch = [torch.as_tensor(t).to(device) for t in
             (tab.x[rows], tab.terms[bank_rows,:cfg.order+1], labels[positions].astype(np.int64))]
    keys = ("width","depth","heads","groups","num_freq","order","dropout","kan_layers","k","ff_multiplier")
    base = ScaledNoFo(**{k:getattr(cfg,k) for k in keys})
    fp, bf = [train(deepcopy(base).to(device), mode, cfg, device, batch, a.steps)
              for mode in ("fp32","bf16")]
    names = set(dict(base.named_parameters()))
    audit = dict(config=str(a.config), device=str(device), seed=cfg.seed, train_batch=a.batch_size,
                 dropout_disabled=True, steps=a.steps, same_initialization=True,
                 steps_fp32=fp["rows"], steps_bf16=bf["rows"], step1_logits=summarize(bf["logits"],fp["logits"]),
                 step1_gradients={}, final_weight_updates={}, mapped_frequency_change=summarize(bf["movement"],fp["movement"]))
    for k in sorted(names):
        if k not in fp["gradients"] or k not in bf["gradients"]:
            raise RuntimeError("Missing gradient: "+k)
        audit["step1_gradients"][k] = summarize(bf["gradients"][k],fp["gradients"][k])
        audit["final_weight_updates"][k] = summarize(bf["updates"][k],fp["updates"][k])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out,audit)
    print(json.dumps({k:audit[k] for k in ("steps_fp32","steps_bf16","step1_logits","mapped_frequency_change")},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
