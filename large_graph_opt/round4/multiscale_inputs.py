"""Precompute label-free neighborhood features for the fourth-round training entry."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
import torch

from large_graph_opt.features import undirected_adjacency
from large_graph_opt.round3.run import digest
from large_graph_opt.round4.graph_features import neighbor_mean


def directed_adjacency(edges, nodes):
    src, dst = edges.T
    keep = src != dst
    a = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.float32), (src[keep], dst[keep])),
                          shape=(nodes, nodes))
    a.data.fill(1)
    return a


def undirected_moments(adjacency, x):
    # Accumulate squared deviations about each row mean, avoiding cancellation
    # for nearly constant coordinates. Isolates have mean and deviation zero.
    x = x.astype(np.float64)
    mean = neighbor_mean(adjacency, x)
    degree = np.diff(adjacency.indptr)
    row = np.repeat(np.arange(len(x)), degree)
    variance = np.zeros_like(mean)
    for start in range(0, len(row), 8192):
        piece = slice(start, start + 8192)
        delta = x[adjacency.indices[piece]] - mean[row[piece]]
        np.add.at(variance, row[piece], delta * delta)
    return mean, np.sqrt(variance / np.maximum(degree[:, None], 1))


def make(root, dataset, output, with_one_hop=False):
    roman = dataset == "roman-empire"
    if dataset not in ("roman-empire", "ogbn-arxiv") or (roman and with_one_hop):
        raise ValueError("--with-one-hop is supported only for ogbn-arxiv")
    cache = root / "nofo_cache" / dataset / "graph.pt"
    # Native tuple order is (e, u, x, y); row order always comes from the
    # official feature tensor. Labels and split indices play no part here.
    x = torch.load(cache, map_location="cpu", weights_only=True)[2].numpy()
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"{cache}: expected finite float32 official features [nodes, features]")
    nodes, width = x.shape
    edge_file = root / ("roman_empire.npz" if roman else "arxiv_edges.npz")
    with np.load(edge_file, allow_pickle=False) as archive:
        edges = archive["edges"]
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError(f"{edge_file}: expected integer edges [E, 2]")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes):
        raise ValueError(f"{edge_file}: edge endpoint outside the official graph")

    if roman:
        adjacency = undirected_adjacency(edges, nodes)
        layouts = {"undir_moments": ("undirected_mean", "undirected_population_std")}
    else:
        adjacency = directed_adjacency(edges, nodes)
        reverse = adjacency.T.tocsr()
        layouts = {"dir_twohop": ("outgoing_two_hop", "incoming_two_hop")}
        if with_one_hop:
            layouts["dir_one_twohop"] = ("outgoing_one_hop", "incoming_one_hop", *layouts["dir_twohop"])

    manifest_name = f"{dataset}-multiscale.json"
    manifest = dict(dataset=dataset, graph_sha256=digest(cache), edges_sha256=digest(edge_file),
                    input_shape=list(x.shape), nodes=nodes, adjacency_nnz=adjacency.nnz,
                    adjacency="undirected" if roman else "source cites target",
                    self_loops="removed", duplicates="coalesced", empty_neighborhood="zero",
                    normalization="uniform neighbor mean at each step", artifacts={})
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="multiscale-") as folder:
        stage = Path(folder)
        matrices = {}
        try:
            for name, blocks in layouts.items():
                filename = f"{dataset}-{name}.npy"
                shape = (nodes, len(blocks) * width)
                matrices[name] = np.lib.format.open_memmap(stage / filename, mode="w+", dtype=np.float32, shape=shape)
                columns = [f"{block}[{i}]" for block in blocks for i in range(width)]
                manifest["artifacts"][name] = dict(file=filename, shape=shape, dtype="float32", columns=columns)
            for start in range(0, width, 32):
                stop = min(start + 32, width)
                chunk = np.ascontiguousarray(x[:, start:stop])
                if roman:
                    values = dict(zip(layouts["undir_moments"], undirected_moments(adjacency, chunk)))
                else:
                    out1, in1 = neighbor_mean(adjacency, chunk), neighbor_mean(reverse, chunk)
                    values = dict(outgoing_one_hop=out1, incoming_one_hop=in1,
                                  outgoing_two_hop=neighbor_mean(adjacency, out1),
                                  incoming_two_hop=neighbor_mean(reverse, in1))
                for name, blocks in layouts.items():
                    for i, block in enumerate(blocks):
                        data = np.asarray(values[block], dtype=np.float32)
                        if not np.isfinite(data).all():
                            raise ArithmeticError(f"Nonfinite derived feature in {name}/{block}")
                        matrices[name][:, i * width + start:i * width + stop] = data
        finally:
            for matrix in matrices.values():
                matrix.flush()
                matrix._mmap.close()

        for record in manifest["artifacts"].values():
            path = stage / record["file"]
            record["sha256"] = digest(path)
            path.replace(output / path.name)
        path = stage / manifest_name
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(output / manifest_name)
    print(output / manifest_name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("roman-empire", "ogbn-arxiv"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/extra"))
    parser.add_argument("--with-one-hop", action="store_true", help="Also cache concatenated arxiv one- and two-hop means")
    args = parser.parse_args()
    make(args.root, args.dataset, args.out, args.with_one_hop)
