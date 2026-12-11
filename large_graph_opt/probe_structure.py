"""Compare validation-only linear probes with a fixed ridge penalty."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from features import degree_features, undirected_adjacency


def score(x, y, train, valid, classes):
    z = x.astype(np.float64)
    z -= z[train].mean(axis=0)
    z /= np.maximum(z[train].std(axis=0), 1e-6)
    z = np.column_stack((z, np.ones(len(z))))
    t = z[train]
    regularizer = np.eye(t.shape[1]) * (.001 * len(t))
    regularizer[-1, -1] = 0
    w = np.linalg.solve(t.T @ t + regularizer, t.T @ np.eye(classes)[y[train]])
    return float(np.mean((z[valid] @ w).argmax(axis=1) == y[valid]))


def main(root, dataset):
    cache = root / "nofo_cache" / dataset
    _, _, x, y = torch.load(cache / "graph.pt", map_location="cpu", weights_only=True)
    x, y = x.numpy(), y.numpy().reshape(-1)
    if dataset == "roman-empire":
        with np.load(root / "roman_empire.npz") as z:
            edges = z["edges"]
        splits, classes = range(3), 18
    else:
        edges = np.loadtxt(root / "arxiv/raw/edge.csv.gz", dtype=np.int32, delimiter=",")
        splits, classes = range(1), 40
    adj = undirected_adjacency(edges, len(x))
    structure = degree_features(adj)
    mean = (adj @ x) / np.maximum(np.diff(adj.indptr)[:, None], 1).astype(np.float32)
    output = {}
    with np.load(cache / "splits.npz") as ids:
        for name, feat in (("X", x), ("X_degree", np.column_stack((x, structure))),
                           ("X_neighbor", np.column_stack((x, mean))),
                           ("X_neighbor_degree", np.column_stack((x, mean, structure)))):
            output[name] = [score(feat, y, ids[f"train_{i}"], ids[f"valid_{i}"], classes) for i in splits]
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dataset", choices=("roman-empire", "ogbn-arxiv"), required=True)
    a = p.parse_args()
    print(json.dumps(main(a.root, a.dataset), indent=2))
