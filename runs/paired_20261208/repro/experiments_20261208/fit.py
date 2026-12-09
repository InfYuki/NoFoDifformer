"""Fit a full-graph classifier using train and validation node indices.

Both methods select the first epoch with the best unfiltered validation accuracy
and stop after consecutive epochs without a strict decrease in validation CE.
The NoFo output filter is applied to the selected checkpoint's logits.
"""

import importlib.util
import math
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from ablations.protocol import ROOT
from models.nofo_output_filter import SpectralLogitFilter
from nofo_device import accelerator_backend, seed_all
from scripts.train_nofo_candidates import model_for


GROK_PATH = ROOT / "grokformer_reproduction" / "upstream" / "model.py"


@lru_cache(maxsize=None)
def _official_grok(path):
    spec = importlib.util.spec_from_file_location("dec08_official_grok", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GrokFormer


def _model(method, config, nclass, features, grok_path):
    if method == "nofo":
        arm, grok = "band_residual", None
    elif method == "grok":
        arm, grok = "grok", _official_grok(Path(grok_path).resolve())
    else:
        raise ValueError("Unknown method %r" % method)
    return model_for(arm, config, nclass, features.size(1), features.device, grok)


def _head(method, t):
    t = float(t)
    if not math.isfinite(t) or (method == "grok" and t != 0.0):
        raise ValueError("Supply a finite filter strength for NoFo and zero for GrokFormer")
    return SpectralLogitFilter(t)


def _node_indices(indices, features):
    idx = torch.as_tensor(indices, device=features.device)
    if idx.ndim != 1 or not idx.numel() or idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("Node indices must be a nonempty vector of integers")
    idx = idx.long()
    if idx.min().item() < 0 or idx.max().item() >= features.size(0):
        raise ValueError("Node index out of bounds")
    return idx


@torch.no_grad()
def score_logits(logits, labels):
    """Compute accuracy (fraction) and mean cross-entropy on corresponding rows."""
    if labels.ndim != 1 or logits.ndim != 2 or len(labels) != len(logits) or not len(labels):
        raise ValueError("Expected nonempty class logits and one label per row")
    labels = labels.to(device=logits.device, dtype=torch.long)
    loss = F.cross_entropy(logits, labels).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite cross-entropy")
    correct = (logits.argmax(dim=1) == labels).sum().item()
    return {"accuracy": correct / len(labels), "loss": loss}


def fit(method, config, seed, graph, labels, train_idx, val_idx, *,
        nclass, max_epochs, patience, t=0.0, grok_path=GROK_PATH):
    """Return JSON-ready metrics and a detached CPU backbone state_dict.

    graph is (e, U, X) on the training device. Labels may be on CPU. nclass
    comes from dataset metadata. The explicit epoch cap and patience govern
    both methods. Times include initialization, fitting and validation replay.
    Peak byte counts come from the allocator on the input tensor's device.
    """
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    e, u, x = graph
    device = x.device
    train_idx = _node_indices(train_idx, x)
    val_idx = _node_indices(val_idx, x)
    used = torch.cat((train_idx, val_idx))
    if used.unique().numel() != used.numel():
        raise ValueError("Train and validation must have distinct, disjoint nodes")
    if labels.ndim != 1 or len(labels) != x.size(0):
        raise ValueError("Provide one class index per node")
    train_y = labels[train_idx.to(labels.device)].to(device=device, dtype=torch.long)
    val_y = labels[val_idx.to(labels.device)].to(device=device, dtype=torch.long)
    head = _head(method, t)
    backend = accelerator_backend(device)
    if backend is not None:
        backend.synchronize(device)
        allocated_at_start = backend.memory_allocated(device)
        backend.reset_peak_memory_stats(device)
    started = time.monotonic()
    seed_all(seed, device)
    net = _model(method, config, nclass, x, grok_path)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])
    history = []
    best_accuracy, min_ce, age = -1., float("inf"), 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(net(e, u, x)[train_idx], train_y)
        loss.backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            scores = score_logits(net(e, u, x)[val_idx], val_y)
        acc, ce = scores["accuracy"], scores["loss"]
        history.append({"epoch": epoch, "val_accuracy": acc, "val_loss": ce})
        if acc > best_accuracy:
            best_accuracy, selected_ce, best_epoch = acc, ce, epoch
            state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        if ce < min_ce:
            min_ce, age = ce, 0
        else:
            age += 1
        if age >= patience:
            break

    net.load_state_dict(state, strict=True)
    net.eval()
    with torch.no_grad():
        raw = net(e, u, x)
        replay = score_logits(raw[val_idx], val_y)
        if (replay["accuracy"] != best_accuracy
                or not math.isclose(replay["loss"], selected_ce, rel_tol=1e-6, abs_tol=1e-7)):
            raise RuntimeError("Selected checkpoint did not reproduce its validation metrics")
        selected = score_logits(head(e, u, raw)[val_idx], val_y)
    peak_bytes = peak_extra = peak_reserved = None
    if backend is not None:
        backend.synchronize(device)
        peak_bytes = backend.max_memory_allocated(device)
        peak_extra = peak_bytes - allocated_at_start
        peak_reserved = backend.max_memory_reserved(device)
    metrics = dict(
        val_accuracy=selected["accuracy"], val_loss=selected["loss"],
        raw_val_accuracy=best_accuracy, raw_val_loss=selected_ce,
        best_epoch=best_epoch, epochs=epoch, history=history,
        parameters=sum(p.numel() for p in net.parameters()),
        elapsed_seconds=time.monotonic() - started,
        device=str(device), peak_device_allocated_bytes=peak_bytes, peak_device_extra_bytes=peak_extra,
        peak_device_reserved_bytes=peak_reserved,
        peak_cuda_allocated_bytes=peak_bytes if device.type == "cuda" else None,
        peak_cuda_extra_bytes=peak_extra if device.type == "cuda" else None,
        peak_cuda_reserved_bytes=peak_reserved if device.type == "cuda" else None,
    )
    return metrics, state


@torch.no_grad()
def predict(method, config, state_dict, graph, indices, *, nclass, t=0.0, grok_path=GROK_PATH):
    """Replay a selected state and return logits for the requested node indices."""
    e, u, x = graph
    idx = _node_indices(indices, x)
    head = _head(method, t)
    net = _model(method, config, nclass, x, grok_path)
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    return head(e, u, net(e, u, x))[idx]
