"""Standalone experiment bookkeeping; no Optuna/OGB/DGL import required."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from nofo_device import seed_all as seed_device

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
FIELDS = {"nlayer", "k", "num_layers", "num_freq", "Omega", "delta_min", "hidden_dim",
          "dim", "nheads", "lr", "weight_decay", "feat_dropout", "tran_dropout", "prop_dropout"}


def resolve(path):
    return (ROOT / path).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_all(seed, device=None):
    if device is None:
        # Older callers seed all registered devices.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    else:
        seed_device(seed, device)
    if device is None or torch.device(device).type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_config(raw):
    config = raw.get("config", raw)
    if set(config) != FIELDS:
        raise ValueError(f"Config fields: missing={FIELDS-set(config)}, extra={set(config)-FIELDS}")
    for name in ("nlayer", "k", "num_layers", "num_freq", "hidden_dim", "dim", "nheads"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["dim"] % 2:
        raise ValueError("dim must be even")
    for name in FIELDS - {"nlayer", "k", "num_layers", "num_freq", "hidden_dim", "dim", "nheads"}:
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if config["lr"] <= 0 or config["Omega"] <= 0:
        raise ValueError("lr and Omega must be positive")
    if config["delta_min"] < 0 or config["weight_decay"] < 0:
        raise ValueError("delta_min and weight_decay must be nonnegative")
    for name in ("feat_dropout", "tran_dropout", "prop_dropout"):
        if not 0 <= config[name] < 1:
            raise ValueError(f"{name} must be in [0,1)")
    return dict(config)


def read_config(path):
    return validate_config(json.loads(path.read_text(encoding="utf-8-sig")))


def get_split(y, nclass, seed, source=None):
    if source is not None:
        with np.load(source / f"split_{seed:02d}" / "split.npz", allow_pickle=False) as saved:
            arrays = [saved[name] for name in ("train", "valid", "test")]
            if any(a.ndim != 1 or a.dtype.kind not in "iu" for a in arrays):
                raise ValueError("Split indices must be one-dimensional integer arrays")
            split = tuple(torch.as_tensor(a.astype(np.int64)) for a in arrays)
    else:
        # Exact ordinary-dataset algorithm in utils.get_split. The original seed
        # argument is unused; explicitly seed torch before the randperm calls.
        seed_all(seed, "cpu")
        per_class = int(round(0.6 * len(y) / nclass))
        val_count = int(round(0.2 * len(y)))
        classes = []
        for label in range(nclass):
            indices = (y == label).nonzero().view(-1)
            classes.append(indices[torch.randperm(len(indices))])
        train = torch.cat([a[:per_class] for a in classes])
        rest = torch.cat([a[per_class:] for a in classes])
        rest = rest[torch.randperm(len(rest))]
        split = (train, rest[:val_count], rest[val_count:])
    joined = torch.cat(split)
    if (any(len(a) == 0 for a in split) or len(joined) != len(y)
            or joined.min() < 0 or joined.max() >= len(y)
            or torch.unique(joined).numel() != len(y)):
        raise ValueError(f"Invalid or empty train/valid/test split: seed {seed}")
    return split


def accuracy(logits, y):
    return (logits.argmax(-1) == y).float().mean().item()


def save_spectral(model, path):
    encoder = model.eig_encoder
    payload = {"alpha": model.alpha.weight.detach().cpu().numpy()} if hasattr(model.alpha, "weight") else {}
    if hasattr(encoder, "_construct_freqs"):
        for layer in range(encoder.num_layers):
            payload[f"omega_{layer}"] = encoder._construct_freqs(layer).detach().cpu().numpy()
    # Includes all actual theta/beta/readouts (or MLP weights), not just one bank.
    for name, value in encoder.state_dict().items():
        payload[name] = value.detach().cpu().numpy()
    with torch.no_grad():
        grid = torch.linspace(0, 2, 512, device=next(model.parameters()).device)
        payload["response_grid"] = grid.cpu().numpy()
        payload["response"] = model.alpha(torch.cat(encoder(grid), dim=1)).cpu().numpy()
    np.savez_compressed(path, **payload)
