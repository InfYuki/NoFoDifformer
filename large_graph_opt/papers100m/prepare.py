"""Prepare official ogbn-papers100M raw features, splits and a full-graph Chebyshev bank.

Run on a large-memory host with local SSD. Completed extraction and FP32 orders
survive process restarts. Consumers should wait for metadata.json.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import shutil
from time import monotonic
from zipfile import ZipFile

import numpy as np
from scipy import sparse


NODES, EDGES, WIDTH, CLASSES = 111059956, 1615685872, 128, 172
SPLITS = ("train", "valid", "test")


def log(message):
    print(message, flush=True)


def publish_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def exclusive(path):
    # Kernel releases the lock if the process dies. Keep its inode across retries.
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if not f.tell():
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def member(z, suffix):
    matches = [i for i in z.infolist() if i.filename == suffix or i.filename.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member ending in {suffix}, found {len(matches)}")
    return matches[0]


def extract(z, suffix, dest):
    info = member(z, suffix)
    if dest.is_file() and dest.stat().st_size == info.file_size:
        return
    log(f"Extracting {info.filename} ({info.file_size:,} bytes)")
    tmp = dest.with_suffix(".partial")
    with z.open(info) as src, tmp.open("wb") as out:
        shutil.copyfileobj(src, out, 8 << 20)
    if tmp.stat().st_size != info.file_size:
        raise ValueError(f"Incomplete member {info.filename}")
    tmp.replace(dest)


def load(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def checked(path, shape, dtype):
    a = load(path)
    if a.shape != shape or a.dtype != dtype:
        raise ValueError(f"Invalid {path}: {a.shape} {a.dtype}")
    return a


def save(path, array):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
    tmp.replace(path)


def splits(z, work, out):
    extract(z, "raw/node-label.npz", work / "labels.npz")
    with np.load(work / "labels.npz", allow_pickle=False) as f:
        y = f["node_label"]
    if y.shape not in ((NODES,), (NODES, 1)):
        raise ValueError(f"Unexpected label shape {y.shape}")
    y = y.reshape(NODES)
    ids = {}
    for name in SPLITS:
        with z.open(member(z, f"split/time/{name}.csv.gz")) as src, gzip.GzipFile(fileobj=src) as csv:
            rows = np.loadtxt(csv, dtype=np.int64, ndmin=1)
        if rows.ndim != 1 or not rows.size or rows.min() < 0 or rows.max() >= NODES:
            raise ValueError(f"Invalid {name} indices")
        ids[name] = rows
    all_rows = np.concatenate(list(ids.values()))
    if np.unique(all_rows).size != len(all_rows):
        raise ValueError("Duplicate nodes within or across splits")
    for name, rows in ids.items():
        labels = y[rows]
        if not (np.isfinite(labels) & (labels == np.floor(labels)) & (labels >= 0) & (labels < CLASSES)).all():
            raise ValueError(f"Invalid {name} labels")
        save(out / (name + ".npy"), rows)
        save(out / ("y_" + name + ".npy"), labels.astype(np.int64))
    return {name: len(rows) for name, rows in ids.items()}


def normalized_graph(path, parts):
    edges = load(path)
    if edges.shape != (2, EDGES) or edges.dtype.kind not in "iu":
        raise ValueError(f"Invalid edge index {edges.shape} {edges.dtype}")
    log(f"Building binary CSR from {EDGES:,} directed edges")
    directed = sparse.coo_matrix((np.ones(EDGES, dtype=bool), (edges[0], edges[1])),
                                 shape=(NODES, NODES)).tocsr()
    graph = directed.maximum(directed.T).tocsr()
    del directed
    if np.any(graph.diagonal()):
        graph.setdiag(False)
        graph.eliminate_zeros()
    graph.sort_indices()
    degree = np.diff(graph.indptr)
    inv = np.maximum(degree, 1).astype(np.float32) ** np.float32(-0.5)
    weights = np.empty(graph.nnz, np.float32)
    for s in parts:
        lo, hi = graph.indptr[s.start], graph.indptr[s.stop]
        weights[lo:hi] = -np.repeat(inv[s], degree[s]) * inv[graph.indices[lo:hi]]
    graph.data = weights
    stats = {"nnz": int(graph.nnz), "isolates": int(np.count_nonzero(degree == 0)),
             "max_degree": int(degree.max())}
    return graph, stats


def order_path(work, k):
    return work / f"order-{k}.npy"


def order_cache(work, x, parts, max_order, workers):
    shape = (NODES, WIDTH + 1)
    graph = None
    stats_path = work / "graph.json"
    for k in range(max_order + 1):
        dest = order_path(work, k)
        if dest.exists():
            checked(dest, shape, np.float32)
            log(f"Reusing complete order {k}")
            continue
        old = load(order_path(work, k - 2)) if k >= 2 else None
        prev = load(order_path(work, k - 1)) if k >= 1 else None
        if k and graph is None:
            graph, stats = normalized_graph(work / "edge.npy", parts)
            publish_json(stats_path, stats)
            log(f"Symmetric graph: {stats}")
        tmp = dest.with_suffix(".partial")
        dest_array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        def step(s):
            if k == 0:
                dest_array[s, :-1] = x[s]
                dest_array[s, -1] = 1
            else:
                values = graph[s] @ prev
                if k >= 2:
                    values *= 2
                    values -= old[s]
                dest_array[s] = values
            if not np.isfinite(dest_array[s]).all():
                raise ValueError(f"Nonfinite order {k} at rows {s}")
        start = monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(step, parts), 1):
                if i == len(parts) or i % max(1, len(parts) // 20) == 0:
                    log(f"Order {k}/{max_order}: {i}/{len(parts)} blocks ({monotonic()-start:.0f}s)")
        dest_array.flush()
        del dest_array
        tmp.replace(dest)
    return json.loads(stats_path.read_text()) if max_order else {}


def pack(out, work, parts, order):
    shape = (NODES, order + 1, WIDTH + 1)
    arrays = [load(order_path(work, k)) for k in range(order + 1)]
    tmp = work / "cheb.partial"
    bank = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
    with np.errstate(over="raise", invalid="raise"):
        for s in parts:
            for k, array in enumerate(arrays):
                bank[s, k] = array[s]
    bank.flush()
    sample = np.linspace(0, NODES-1, min(128, NODES), dtype=int)
    for k, a in enumerate(arrays):
        if not np.array_equal(bank[sample, k], a[sample].astype(np.float16)):
            raise ValueError(f"Saved FP16 values disagree at order {k}")
    del bank
    tmp.replace(out / "cheb.npy")


def validate(out, meta):
    checked(out / "x.npy", (NODES, WIDTH), np.float32)
    checked(out / "cheb.npy", (NODES, meta["order"] + 1, WIDTH + 1), np.float16)
    for name in SPLITS:
        for prefix in ("", "y_"):
            checked(out / (prefix + name + ".npy"), (meta["splits"][name],), np.int64)


def cleanup(work, order):
    if not work.is_dir():
        return
    files = ["data.npz", "labels.npz", "edge.npy", "graph.json", "cheb.partial"]
    for k in range(order + 1):
        files.append(order_path(work, k).name)
    for name in files:
        (work / name).unlink(missing_ok=True)
    work.rmdir()


def build(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / ".prepare.lock"), ZipFile(args.archive) as z:
        # Bind restarts to the exact ZIP manifest and algorithm version.
        identity = dict(version=1, order=args.order, members=[
            [i.filename, i.file_size, i.CRC] for i in z.infolist() if not i.is_dir()])
        state = out / ".prepare.json"
        if state.exists():
            if json.loads(state.read_text()) != identity:
                raise ValueError("Output directory belongs to a different archive or order")
        else:
            if any(f.name != ".prepare.lock" for f in out.iterdir()):
                raise ValueError("Expected a new or empty output directory")
            publish_json(state, identity)
        work = out / ".prepare-work"
        meta_path = out / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            validate(out, meta)
            cleanup(work, args.order)
            log(f"Verified completed cache {out}")
            return
        work.mkdir(exist_ok=True)
        parts = [slice(i, min(i + args.row_block, NODES)) for i in range(0, NODES, args.row_block)]
        extract(z, "raw/data.npz", work / "data.npz")
        with ZipFile(work / "data.npz") as data:
            extract(data, "node_feat.npy", out / "x.npy")
            extract(data, "edge_index.npy", work / "edge.npy")
        x = checked(out / "x.npy", (NODES, WIDTH), np.float32)
        counts = splits(z, work, out)
        graph = order_cache(work, x, parts, args.order, args.workers)
        pack(out, work, parts, args.order)
        meta = dict(dataset="ogbn-papers100M", split="time", splits=counts, num_classes=CLASSES,
                    nodes=NODES, edges=EDGES, width=WIDTH, order=args.order, graph=graph,
                    operator="L-I = -D^-1/2 A D^-1/2; binary undirected graph without self-loops",
                    channels="T_m(L-I)[X,1]", recurrence_dtype="float32", storage_dtype="float16",
                    features="official raw node_feat", shape=[NODES, args.order + 1, WIDTH + 1])
        validate(out, meta)
        publish_json(meta_path, meta)
        cleanup(work, args.order)
        log(f"Published {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", "--zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--row-block", type=int, default=65536)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    if args.order < 0 or min(args.workers, args.row_block) < 1:
        p.error("Provide a nonnegative order and positive workers and row-block")
    build(args)


if __name__ == "__main__":
    main()
