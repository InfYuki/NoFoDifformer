"""Cache label-free neighborhood inputs on CPU for paired transductive experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from large_graph_opt.features import undirected_adjacency


def neighbor_mean(a, x):
    count = np.diff(a.indptr).astype(np.float32)
    return (a @ x) / np.maximum(count[:, None], 1)


def make(root, dataset, output):
    cache = root / "nofo_cache" / dataset / "graph.pt"
    x = torch.load(cache, map_location="cpu", weights_only=True)[2].numpy().astype(np.float32, copy=False)
    roman = dataset == "roman-empire"
    edges_file = root / ("roman_empire.npz" if roman else "arxiv_edges.npz")
    with np.load(edges_file) as data:
        edges = data["edges"]
    u = undirected_adjacency(edges, len(x))
    records = {}
    output.mkdir(parents=True, exist_ok=True)

    def save(name, features):
        if features.shape[0] != len(x) or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature matrix {name}")
        path = output / f"{dataset}-{name}.npy"
        np.save(path, features.astype(np.float32, copy=False), allow_pickle=False)
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        records[name] = dict(shape=features.shape, sha256=digest.hexdigest())

    undirected_mean = neighbor_mean(u, x)
    if roman:
        save("neighbor_delta", undirected_mean - x)
    else:
        src, dst = edges.T
        keep = src != dst
        a = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.float32), (src[keep], dst[keep])), shape=u.shape)
        a.data.fill(1)
        a.sort_indices()
        at = a.T.tocsr()
        save("dir_degree", np.log1p(np.stack((np.diff(a.indptr), np.diff(at.indptr)), axis=1)))
        outgoing = neighbor_mean(a, x)
        incoming = neighbor_mean(at, x)
        save("dir_means", np.concatenate((outgoing, incoming), axis=1))
        # Two undirected moments supply the same number of real input columns.
        second_moment = neighbor_mean(u, np.square(x))
        std = np.sqrt(np.maximum(second_moment - np.square(undirected_mean), 0))
        save("undir_moments", np.concatenate((undirected_mean, std), axis=1))
    (output / f"{dataset}.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/extra"))
    parser.add_argument("dataset", choices=("roman-empire", "ogbn-arxiv"))
    args = parser.parse_args()
    make(args.root, args.dataset, args.out)
