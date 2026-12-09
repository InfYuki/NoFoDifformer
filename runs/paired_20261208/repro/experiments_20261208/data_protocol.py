"""Load the six node-ID graphs and construct fixed-pool, stratified evaluation splits."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import sparse
import torch


DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")


@dataclass
class GraphData:
    e: torch.Tensor
    u: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    eligible: torch.Tensor
    metadata: dict


@dataclass
class Split:
    train: torch.Tensor
    valid: torch.Tensor
    test: torch.Tensor
    metadata: dict


def _index_hash(index):
    """SHA-256 of sorted zero-based node IDs in little-endian signed int64."""
    return sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


def _actor_graph(root, e, u, cached_x, cached_y):
    raw = root / "node_raw_data" / "actor" / "raw"
    nodes = raw / "out1_node_feature_label.txt"
    edges = raw / "out1_graph_edges.txt"
    n, width = cached_x.shape
    labels = np.full(n, -1, dtype=np.int64)
    x = np.zeros((n, width), dtype=np.float32)
    row_ids = []
    with nodes.open(encoding="utf8") as stream:
        next(stream)
        for line in stream:
            if not line.strip():
                continue
            node_text, features, label = line.rstrip("\r\n").split("\t")
            node = int(node_text)
            if not 0 <= node < n or labels[node] != -1 or int(label) < 0:
                raise ValueError("Invalid or duplicate Actor node ID or label")
            ids = [int(k) for k in features.split(",") if k.strip()]
            if ids and not (0 <= min(ids) and max(ids) < width):
                raise ValueError("Actor raw feature ID exceeds cache width")
            row_ids.append(node)
            labels[node] = int(label)
            x[node, ids] = 1
    if len(row_ids) != n:
        raise ValueError("Actor raw nodes do not cover the graph")
    x /= np.maximum(1, x.sum(axis=1, keepdims=True))
    row_ids = np.asarray(row_ids)
    cached_x, cached_y = cached_x.numpy(), cached_y.numpy()

    def matches(order):
        return dict(features=int(np.isclose(cached_x, x[order], rtol=1e-6, atol=1e-8).all(axis=1).sum()),
                    labels=int(np.count_nonzero(cached_y == labels[order])))

    by_id, by_row = matches(np.arange(n)), matches(row_ids)
    if min(by_id.values()) == n:
        cache_order = "node_id"
    elif min(by_row.values()) == n:
        cache_order = "raw_file_row"
    else:
        raise ValueError("Actor cached features/labels match neither raw ordering")

    edge = np.loadtxt(str(edges), skiprows=1, delimiter="\t", dtype=np.int64, ndmin=2)
    if edge.shape[1] != 2 or edge.min() < 0 or edge.max() >= n:
        raise ValueError("Invalid Actor raw edge endpoints")
    adjacency = sparse.coo_matrix((np.ones(len(edge)), edge.T), shape=(n, n)).tocsr()
    adjacency = (adjacency + adjacency.T).tocsr()
    adjacency.data.fill(1)
    scale = sparse.diags(np.maximum(1, np.asarray(adjacency.sum(axis=1)).ravel()) ** -0.5)
    normalized = (scale @ adjacency @ scale).tocsr()
    eig = e.numpy()
    informative = np.flatnonzero(np.abs(1 - eig) > 0.15)
    if informative.size == 0:
        raise ValueError("No informative Actor eigenvectors to audit")
    modes = informative[np.linspace(0, informative.size - 1, min(24, informative.size), dtype=int)]
    vec = u.numpy()[:, modes].astype(np.float64)
    norms = np.linalg.norm(vec, axis=0)
    if not np.allclose(norms, 1., rtol=1e-4, atol=1e-6):
        raise ValueError("Actor cached eigenvectors are not unit vectors")
    expected = vec * (1. - eig[modes])
    residuals = np.linalg.norm(normalized @ vec - expected, axis=0) / norms
    if not (np.isfinite(residuals).all() and residuals.max() < 1e-5):
        raise ValueError("Actor spectral basis failed the raw node-ID edge audit")
    row_residual = np.linalg.norm(normalized[row_ids][:, row_ids] @ vec - expected) / np.linalg.norm(vec)
    audit = dict(cache_order=cache_order, output_order="node_id", matches_by_node_id=by_id,
                 matches_by_file_row=by_row, file_rows_not_at_node_id=int((row_ids != np.arange(n)).sum()),
                 modes=modes.tolist(), residual_max=float(residuals.max()),
                 residual_node_id=float(np.linalg.norm(normalized @ vec - expected) / np.linalg.norm(vec)),
                 residual_file_order=float(row_residual), nodes_sha256=sha256(nodes.read_bytes()).hexdigest(),
                 edges_sha256=sha256(edges.read_bytes()).hexdigest())
    return torch.from_numpy(x), torch.from_numpy(labels), audit


def load_graph(root, dataset):
    """Load CPU tensors. Unknown one-hot labels are -1 and stay in the graph."""
    root = Path(root)
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset: " + str(dataset))
    e, u, x, raw_y = torch.load(root / "data" / (dataset + ".pt"), map_location="cpu")
    if u.shape != (x.shape[0], e.numel()) or e.ndim != 1 or raw_y.shape[0] != x.shape[0]:
        raise ValueError("Inconsistent cache dimensions for " + dataset)
    if raw_y.ndim == 2 and raw_y.shape[1] > 1:
        if not (((raw_y == 0) | (raw_y == 1)).all() and (raw_y.sum(1) <= 1).all()):
            raise ValueError("Invalid one-hot labels for " + dataset)
        eligible = raw_y.sum(1) == 1
        y = raw_y.argmax(1).masked_fill(~eligible, -1)
    else:
        y = raw_y.reshape(-1).long()
        eligible = y >= 0
    audit = None
    if dataset == "actor":
        x, y, audit = _actor_graph(root, e, u, x, y)
        eligible = y >= 0
    if not eligible.any() or (dataset != "citeseer" and not eligible.all()):
        raise ValueError("Unexpected missing labels for " + dataset)
    metadata = dict(dataset=dataset, nodes=len(y), features=x.size(1), eligible=int(eligible.sum()),
                    excluded=int((~eligible).sum()), excluded_indices=np.flatnonzero(~eligible.numpy()).tolist(),
                    class_counts=torch.bincount(y[eligible]).tolist(), actor_alignment=audit)
    return GraphData(e, u, x, y, eligible, metadata)


def _quota(total, tenths, lower, upper):
    """Round half-up then clamp. Integer arithmetic defines all small-class ties."""
    return min(upper, max(lower, (tenths * total + 5) // 10))


def _permute(ids, seed, phase, label):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(phase, label))))
    return rng.permutation(ids)


def _merge(groups):
    return np.sort(np.concatenate(groups)).astype(np.int64, copy=False)


def _partition_summary(labels, nclasses, groups):
    return dict(sizes={k: len(v) for k, v in groups.items()},
                class_counts={k: np.bincount(labels[v], minlength=nclasses).tolist() for k, v in groups.items()},
                index_sha256={k: _index_hash(v) for k, v in groups.items()})


def _split(labels, nclasses, kind, pool_seed, seed, parts, expected):
    indices = {name: _merge(groups) for name, groups in zip(("train", "valid", "test"), parts)}
    actual = _merge(list(indices.values()))
    if not np.array_equal(actual, expected):
        raise RuntimeError("Split integrity check failed")
    meta = _partition_summary(labels, nclasses, indices)
    meta.update(kind=kind, seed=seed, pool_seed=pool_seed)
    return Split(*(torch.from_numpy(i) for i in indices.values()), metadata=meta)


def make_partitions(y, eligible, pool_seed, dev_seeds, confirm_seeds):
    """Return seed-keyed development/confirmation splits plus the fixed pools.

    Split tensors contain sorted global node IDs. The two pool lists in poolmeta
    use the same IDs. A class of size two has one training and one validation
    node in each run. A singleton stays in every training split.
    """
    labels = np.asarray(y, dtype=np.int64)
    mask = np.asarray(eligible)
    if labels.ndim != 1 or labels.shape != mask.shape or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected one CPU class vector and a boolean eligibility mask")
    if labels[mask].min() < 0:
        raise ValueError("Eligible node has an unknown class")
    pool_seed = int(pool_seed)
    dev_seeds, confirm_seeds = tuple(map(int, dev_seeds)), tuple(map(int, confirm_seeds))
    if len(set(dev_seeds)) != len(dev_seeds) or len(set(confirm_seeds)) != len(confirm_seeds):
        raise ValueError("Repeated development or confirmation seed")
    nclasses = int(labels[mask].max()) + 1
    classes = []
    for label in np.unique(labels[mask]):
        ids = np.flatnonzero(mask & (labels == label))
        n_reserve = _quota(len(ids), 4, 1, len(ids) - 2) if len(ids) >= 3 else 0
        permuted = _permute(ids, pool_seed, 0, int(label))
        classes.append((int(label), ids, np.sort(permuted[n_reserve:]), np.sort(permuted[:n_reserve])))

    dev_ids = _merge([row[2] for row in classes])
    reserve_ids = _merge([row[3] for row in classes])
    all_ids = np.flatnonzero(mask)
    poolmeta = _partition_summary(labels, nclasses, {"development": dev_ids, "reserve": reserve_ids})
    poolmeta.update(pool_seed=pool_seed, development_indices=dev_ids.tolist(), reserve_indices=reserve_ids.tolist(),
                    algorithm="PCG64/SeedSequence(seed,spawn_key=(phase,class_id)); sorted int64 IDs; half-up quotas",
                    pool_rule="Reserve 40% per class, cap at n-2, at least one when n>=3. Singleton stays in train.",
                    development_rule="Validation is 25% of development pool per class; retain train and valid if possible.",
                    confirmation_rule="Draw test only from reserve at 20% of total class. Draw validation from all remaining IDs at 20% of total class. Retain train and valid when possible.")

    development = {}
    empty = np.empty(0, dtype=np.int64)
    for seed in dev_seeds:
        train, valid = [], []
        for label, _, ids, _ in classes:
            nvalid = min(len(ids) - 1, max(1, (len(ids) + 2) // 4))
            permuted = _permute(ids, seed, 1, label)
            valid.append(permuted[:nvalid])
            train.append(permuted[nvalid:])
        development[seed] = _split(labels, nclasses, "development", pool_seed, seed,
                                   (train, valid, [empty]), dev_ids)

    confirmation = {}
    for seed in confirm_seeds:
        train, valid, test = [], [], []
        for label, ids, _, reserve in classes:
            ntest = _quota(len(ids), 2, 1, len(reserve))
            held_out = _permute(reserve, seed, 2, label)[:ntest]
            others = np.setdiff1d(ids, held_out, assume_unique=True)
            nvalid = _quota(len(ids), 2, 1, len(others) - 1)
            permuted = _permute(others, seed, 3, label)
            test.append(held_out)
            valid.append(permuted[:nvalid])
            train.append(permuted[nvalid:])
        split = _split(labels, nclasses, "confirmation", pool_seed, seed, (train, valid, test), all_ids)
        if np.intersect1d(split.test.numpy(), dev_ids, assume_unique=True).size:
            raise RuntimeError("Confirmation test overlaps development pool")
        confirmation[seed] = split
    return development, confirmation, poolmeta
