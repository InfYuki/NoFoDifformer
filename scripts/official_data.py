"""Load the prepared NoFo spectral graphs and published node partitions."""

from pathlib import Path

import numpy as np
import torch


DEFAULT_CACHE_ROOT = Path("/data/tiankuan/hzj/NoFoDifformer_Dataset/nofo_cache")
OFFICIAL_SPLITS = {"roman-empire": 10, "ogbn-arxiv": 1}


def official_split_id(dataset, requested=None, run_index=0):
    count = OFFICIAL_SPLITS.get(dataset)
    if count is None:
        if requested is not None:
            raise ValueError(f"--split-id is only supported for {', '.join(OFFICIAL_SPLITS)}")
        return None
    if requested is None:
        return run_index % count
    if not 0 <= requested < count:
        raise ValueError(f"--split-id for {dataset} must be in [0, {count - 1}]")
    return requested


def load_official_data(dataset, cache_root, split_id):
    folder = Path(cache_root) / dataset
    e, u, x, y = torch.load(folder / "graph.pt", map_location="cpu")
    if x.ndim != 2 or y.numel() != x.size(0):
        raise ValueError(f"{folder}: expected node features [N, F] and one label per node")
    nodes = x.size(0)
    if e.ndim != 1 or u.shape != (nodes, e.numel()) or not 0 < e.numel() <= nodes:
        raise ValueError(f"{folder}: expected eigenvalues [r] and eigenvectors [N, r] with 0 < r <= N")
    split = []
    with np.load(folder / "splits.npz", allow_pickle=False) as archive:
        for name in ("train", "valid", "test"):
            indices = archive[f"{name}_{split_id}"]
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size:
                raise ValueError(f"{folder}: invalid {name} indices in split {split_id}")
            split.append(indices)
    indices = np.concatenate(split)
    if (indices.size != nodes or indices.min() < 0 or indices.max() >= nodes
            or np.unique(indices).size != nodes):
        raise ValueError(f"{folder}: split {split_id} must cover every node exactly once")
    return (e, u, x, y.reshape(-1).long()), tuple(split)
