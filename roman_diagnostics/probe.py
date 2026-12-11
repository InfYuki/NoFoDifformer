"""CPU checks and validation-only ridge probes on the Roman-empire data.

Run with python roman_diagnostics/probe.py --dataset-root /path/to/NoFoDifformer_Dataset
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def aggregate(features, source, target):
    sums = torch.zeros_like(features)
    sums.index_add_(0, target, features[source])
    counts = torch.bincount(target, minlength=len(features)).clamp(min=1)
    return sums / counts[:, None]


def ridge_validation(features, labels, splits):
    """Standardize on training rows, leave the constant term unpenalized."""
    features = features.double()
    scores = {}
    for split in (0, 1, 2):
        train, valid = (splits[f"{key}_{split}"] for key in ("train", "valid"))
        data = features[train]
        design = (features - data.mean(0)) / data.std(0).clamp(min=1e-6)
        design = torch.cat([design, torch.ones_like(design[:, :1])], dim=1)
        z = design[train]
        targets = torch.nn.functional.one_hot(labels[train], 18).double()
        penalty = torch.eye(z.shape[1], dtype=z.dtype) * (.001 * len(train))
        penalty[-1, -1] = 0
        weights = torch.linalg.solve(z.T @ z + penalty, z.T @ targets)
        scores[split] = 100 * (design[valid] @ weights).argmax(1).eq(labels[valid]).double().mean().item()
    return scores


def main(root):
    cache = root / "nofo_cache" / "roman-empire"
    path = root / "roman_empire.npz"
    eigenvalues, basis, x, y = torch.load(cache / "graph.pt", map_location="cpu", weights_only=True)
    y = y.flatten()
    with np.load(path, allow_pickle=False) as raw, np.load(cache / "splits.npz", allow_pickle=False) as archive:
        if not np.array_equal(x.numpy(), raw["node_features"]) or not np.array_equal(y.numpy(), raw["node_labels"].flatten()):
            raise ValueError("Cache features or labels differ from the original archive")
        splits = dict(archive)
        masks = {key: raw[key] for key in ("train_masks", "val_masks", "test_masks")}
        sizes = []
        for split in range(10):
            parts = []
            for name, mask in zip(("train", "valid", "test"), masks.values()):
                ids = splits[f"{name}_{split}"]
                if not np.array_equal(np.sort(ids), np.flatnonzero(mask[split])):
                    raise ValueError(f"Cache differs from official {name} split {split}")
                parts.append(ids)
            if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(x))):
                raise ValueError(f"Overlap or missing nodes in split {split}")
            sizes.append([len(ids) for ids in parts])
        i, j = torch.from_numpy(raw["edges"]).T.long()
    if not torch.all(i < j):
        raise ValueError("Expected stored endpoints in strictly increasing node-ID order")
    energy = {}
    u = basis.double()
    xd = x.double()
    for key, matrix in (("raw", xd), ("column_centered", xd - xd.mean(0))):
        energy[key] = ((u.T @ matrix).square().sum() / matrix.square().sum()).item()
    results = {}
    results["X"] = ridge_validation(x, y, splits)
    results["X_low32"] = ridge_validation(torch.cat([x, basis @ (basis.T @ x)], 1), y, splits)
    sym = aggregate(x, torch.cat([i, j]), torch.cat([j, i]))
    results["X_undirected_mean"] = ridge_validation(torch.cat([x, sym], 1), y, splits)
    # Stored edge tuples are ordered by node ID. These groups identify smaller-
    # and larger-ID neighbors, independent of any linguistic edge orientation.
    for seed in (None, 42, 43):
        src, dst = i, j
        if seed is not None:
            flip = torch.rand(len(i), generator=torch.Generator().manual_seed(seed)) < .5
            src, dst = torch.where(flip, j, i), torch.where(flip, i, j)
        blocks = [x, aggregate(x, src, dst), aggregate(x, dst, src)]
        key = "X_neighbor_ID_groups" if seed is None else f"X_random_groups_{seed}"
        results[key] = ridge_validation(torch.cat(blocks, 1), y, splits)
    print(json.dumps(dict(
        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        matched_splits=sizes, labels=[int(y.min()), int(y.max())],
        features_finite=bool(x.isfinite().all()), edge_count=i.numel(),
        stored_lower_ID_first=bool((i < j).all()), edge_homophily=float((y[i] == y[j]).double().mean()),
        rank=basis.size(1), eigenvalue_range=[eigenvalues.min().item(), eigenvalues.max().item()],
        retained_energy_fraction=energy, validation_accuracy_pct=results,
    ), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.dataset_root)
