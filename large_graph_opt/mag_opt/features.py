"""Prepare train-standardized MAG relation tokens and graph-domain Chebyshev features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy import sparse


BASE = ("x", "cite_in", "cite_out", "pap", "paiap", "pfp")
EXTRA = ("cite_cite_in", "cite_cite_out", "cite_pap", "cite_pfp", "pap_cite_out", "pap_pfp")


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def blocks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def fit(x, train, size):
    """Merge batch-centered moments in float64 and use population variance."""
    count = 0
    mean = np.zeros(x.shape[1], np.float64)
    m2 = np.zeros_like(mean)
    for s in blocks(len(train), size):
        batch = x[train[s]].astype(np.float64)
        bmean = batch.mean(0)
        batch -= bmean
        total = count + len(batch)
        delta = bmean - mean
        m2 += np.einsum("ij,ij->j", batch, batch) + delta**2 * (count * len(batch) / total)
        mean += delta * (len(batch) / total)
        count = total
    return mean.astype(np.float32), np.maximum(np.sqrt(m2 / count), 1e-6).astype(np.float32)


def put_half(dest, values):
    if not np.isfinite(values).all() or np.max(np.abs(values), initial=0) > 65504:
        raise ValueError("Nonfinite or overflowing fp16 cache value")
    dest[:] = values


def normalize(name, raw, train, out, stats, size):
    print("Standardizing", name, flush=True)
    mean, std = fit(raw, train, size)
    stats[name + "_mean"], stats[name + "_std"] = mean, std
    dest = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype="float16", shape=raw.shape)
    for s in blocks(len(raw), size):
        put_half(dest[s], (raw[s] - mean) / std)
    dest.flush()


def matmul(matrix, features, executor, size):
    """Partition disjoint output rows; CSR blocks share their indices and data."""
    result = np.empty((matrix.shape[0], features.shape[1]), np.float32)

    def multiply(rows):
        indptr = matrix.indptr[rows.start:rows.stop + 1]
        lo, hi = indptr[0], indptr[-1]
        part = sparse.csr_matrix((matrix.data[lo:hi], matrix.indices[lo:hi], indptr - lo),
                                 shape=(rows.stop - rows.start, matrix.shape[1]), copy=False)
        result[rows] = part @ features

    for _ in executor.map(multiply, blocks(matrix.shape[0], size)):
        pass
    return result


def mean_operator(matrix):
    """Row-wise neighbor mean. Isolates have zero output."""
    degree = np.diff(matrix.indptr)
    matrix.data[:] = np.repeat(1.0 / np.maximum(degree, 1).astype(np.float32), degree)
    return matrix


def extended(raw, graph, meta, train, out, stats, executor, size):
    n = len(raw["x"])
    cite = mean_operator(graph[:n, :n].tocsr())
    for source in ("cite_in", "cite_out", "pap", "pfp"):
        normalize("cite_" + source, matmul(cite, raw[source], executor, size), train, out, stats, size)
    del cite
    start = meta["offsets"]["author"]
    authors = slice(start, start + meta["num_nodes_by_type"]["author"])
    writes = mean_operator(graph[authors, :n].tocsr())
    written_by = mean_operator(graph[:n, authors].tocsr())
    for source in ("cite_out", "pfp"):
        authors_x = matmul(writes, raw[source], executor, size)
        paper_x = matmul(written_by, authors_x, executor, size)
        del authors_x
        normalize("pap_" + source, paper_x, train, out, stats, size)
        del paper_x


def graph_bank(graph, x, n, mean, std, args, out, executor):
    """T_m(L-I)Z on the actual graph, with Z = standardized X times a fixed projection."""
    print("Building Chebyshev bank", args.graph, graph.shape, graph.nnz, flush=True)
    size = args.row_block
    rng = np.random.default_rng(args.seed)
    q, r = np.linalg.qr(rng.standard_normal((x.shape[1], args.width)))
    proj = (q * np.where(np.diag(r) < 0, -1., 1.)).astype(np.float32)
    np.save(out / "projection.npy", proj)
    curr = np.empty((len(x), args.width), np.float32)
    for s in blocks(len(x), size):
        curr[s] = ((x[s] - mean) / std) @ proj
    degree = np.diff(graph.indptr)
    inv = 1 / np.sqrt(np.maximum(degree, 1).astype(np.float32))
    for s in blocks(len(x), size):
        edges = slice(graph.indptr[s.start], graph.indptr[s.stop])
        graph.data[edges] = -np.repeat(inv[s], degree[s]) * inv[graph.indices[edges]]
    bank = np.lib.format.open_memmap(out / "cheb.npy", mode="w+", dtype="float16",
                                     shape=(n, args.order + 1, args.width))
    prev = None
    for k in range(args.order + 1):
        for s in blocks(n, size):
            put_half(bank[s, k], curr[s])
        if k < args.order:
            nxt = matmul(graph, curr, executor, size)
            if prev is not None:
                nxt *= 2
                nxt -= prev
            prev, curr = curr, nxt
        print("Completed Chebyshev order", k, flush=True)
    bank.flush()


def build(args, out):
    cache = args.cache
    meta = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if (meta["dataset"], meta["split"], meta["offsets"]["paper"]) != ("ogbn-mag", "time", 0):
        raise ValueError("Expected an official MAG time-split input cache with papers first")
    if "standardization" in meta:
        raise ValueError("Use the original MAG feature cache")
    n, d = meta["num_nodes_by_type"]["paper"], meta["feature_width"]
    if not (0 < args.width <= d and args.order >= 0 and args.row_block > 0 and args.workers > 0):
        raise ValueError("Invalid order, width, workers or row-block")
    inputs = {"metadata.json": sha(cache / "metadata.json"), "train.npy": sha(cache / "train.npy")}
    train = np.load(cache / "train.npy", allow_pickle=False)
    split = meta["splits"]["train"]
    if (inputs["train.npy"] != split["ids_sha256"] or len(train) != split["count"] or train.ndim != 1
            or train.dtype.kind not in "iu" or len(train) < 1 or train.min() < 0 or train.max() >= n
            or len(np.unique(train)) != len(train)):
        raise ValueError("Invalid official training indices")
    train.sort()

    def path(name):
        inputs[name] = sha(cache / name)
        return cache / name

    raw = {name: np.load(path("paper/" + name + ".npy"), mmap_mode="r", allow_pickle=False)
           for name in BASE}
    if any(x.shape != (n, d) or x.dtype != np.float32 for x in raw.values()):
        raise ValueError("Paper feature matrix differs from metadata")
    stats = {}
    for name, x in raw.items():
        normalize(name, x, train, out, stats, args.row_block)

    graph_view = "full" if args.extended else args.graph
    graph = sparse.load_npz(path(graph_view + "/adj.npz")).tocsr().astype(np.float32, copy=False)
    if graph.shape != (meta["views"][graph_view]["nodes"],) * 2:
        raise ValueError("Unexpected graph shape")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        if args.extended:
            extended(raw, graph, meta, train, out, stats, executor, args.row_block)
            if args.graph == "paper":
                graph = graph[:n, :n].tocsr()
        x = (np.load(path("full/x.npy"), mmap_mode="r", allow_pickle=False)
             if args.graph == "full" else raw["x"])
        if x.shape != (graph.shape[0], d) or x.dtype != np.float32:
            raise ValueError("Graph and source features disagree")
        graph_bank(graph, x, n, stats["x_mean"], stats["x_std"], args, out, executor)
    np.savez(out / "stats.npz", **stats)
    return dict(tokens=list(BASE + (EXTRA if args.extended else ())), graph=args.graph,
                order=args.order, width=args.width, seed=args.seed, rows=n, feature_width=d,
                graph_nodes=int(graph.shape[0]), graph_nnz=int(graph.nnz),
                input_sha256=inputs, sha256={p.name: sha(p) for p in sorted(out.iterdir())},
                storage_dtype="float16", recurrence_dtype="float32", fit_dtype="float64",
                fit_split="train", fit_count=len(train), ddof=0, minimum_std=1e-6,
                operator="T_m(L-I), L-I=-D^(-1/2) A D^(-1/2), no added self edges",
                projection="Fixed seeded orthonormal columns, shared across all orders",
                relation_protocol="Official transductive attributes and edges. Extra cite_ prefixes average "
                                  "over the undirected citation union, pap_ prefixes apply two consecutive "
                                  "row means via the author-paper incidence matrix. All means use raw features.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--graph", choices=("paper", "full"), default="full")
    cli.add_argument("--extended", action="store_true")
    cli.add_argument("--width", type=int, default=16)
    cli.add_argument("--order", type=int, default=16)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--row-block", type=int, default=8192)
    args = cli.parse_args()
    start = monotonic()
    args.cache, args.out = args.cache.resolve(strict=True), args.out.resolve()
    if args.out.exists() or args.cache in args.out.parents:
        cli.error("Use a new output directory outside the input cache")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=args.out.name + "-") as work:
        stage = Path(work) / "features"
        stage.mkdir()
        info = build(args, stage)
        info["elapsed_seconds"] = monotonic() - start
        (stage / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out)
    print("Published", args.out, flush=True)


if __name__ == "__main__":
    main()
