"""Cache exact directed bipartite-lift Chebyshev terms on the official query rows.

A[i,j]=1 when i cites j. P=D_out^(-1/2) A D_in^(-1/2). The two
roles use (L-I)=[[0,-P],[-P.T,0]]. The last feature is constant one.
No edges are added. An original self-citation links distinct role copies.
An isolated role has a zero row in the shifted operator. All propagation is
FP32. Query rows are stored in FP16, indexed by sorted official IDs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse

import prepare


def ranges(size, step):
    return [slice(i, min(size, i + step)) for i in range(0, size, step)]


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def operators(edges, n, block):
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected integer edge_index[2,E]")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Edge endpoint outside the graph")
    # Boolean CSR conversion reduces duplicate citations to one without
    # overflowing integer multiplicities on pathological inputs.
    p = sparse.coo_matrix((np.ones(edges.shape[1], dtype=bool), (edges[0], edges[1])),
                          shape=(n, n)).tocsr()
    dout = np.diff(p.indptr)
    din = np.bincount(p.indices, minlength=n)
    out_scale = np.maximum(dout, 1).astype(np.float32) ** np.float32(-0.5)
    in_scale = np.maximum(din, 1).astype(np.float32) ** np.float32(-0.5)
    weights = np.empty(p.nnz, dtype=np.float32)
    for rows in ranges(n, block):
        lo, hi = p.indptr[rows.start], p.indptr[rows.stop]
        weights[lo:hi] = -np.repeat(out_scale[rows], dout[rows]) * in_scale[p.indices[lo:hi]]
    p.data = weights
    stats = dict(unique_citations=int(p.nnz), zero_out=int((dout == 0).sum()),
                 zero_in=int((din == 0).sum()))
    return (p, p.T.tocsr()), stats


def initial_features(x, cols):
    # SciPy SpMM requires contiguous dense vectors, including for the final
    # stripe. Strided views of the full feature table may incur a copy per task.
    a = np.empty((len(x), cols.stop - cols.start), dtype=np.float32)
    count = max(0, min(cols.stop, x.shape[1]) - cols.start)
    if count:
        a[:, :count] = x[:, cols.start:cols.start + count]
    if cols.stop > x.shape[1]:
        a[:, -1] = 1.0
    return a


def propagate(graphs, first, prev, old, degree, ids, dest, block, workers):
    # roles are stored contiguously to avoid allocating a full array per SpMM
    # call. If ids is given, only final-order output rows are required.
    def step(task):
        role, sl = task
        rows = sl if ids is None else ids[sl]
        signal = first if degree == 1 else prev[1-role]
        v = graphs[role][rows] @ signal
        if degree >= 2:
            previous = first if degree == 2 else old[role]
            v *= 2.0
            v -= previous[rows]
        if not np.isfinite(v).all():
            raise FloatingPointError(f"Nonfinite values at role {role}, order {degree}, rows {sl}")
        dest[role, sl] = v

    tasks = ((role, sl) for role in range(2) for sl in ranges(dest.shape[1], block))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(step, tasks):
            pass


def write_selected(path, roles, ids):
    with np.errstate(over="raise", invalid="raise"):
        values = np.stack([r[ids] for r in roles], axis=1).astype(np.float16)
    if not np.isfinite(values).all():
        raise FloatingPointError("Selected representation exceeds FP16 range")
    prepare.save(path, values)


def stripe(work, x, ids, cols, order, get_graphs, args):
    # Each selected file commits an order. The two full predecessor states are
    # removed only after their replacement and its query rows are published.
    def filename(k, kind):
        return work / f"{cols.start}-{k}-{kind}.npy"

    d = cols.stop - cols.start
    full_shape = (2, len(x), d)
    selected_shape = (len(ids), 2, d)
    init = None
    for k in range(order + 1):
        full = filename(k, "full")
        selected = filename(k, "selected")
        if selected.exists():
            prepare.checked(selected, selected_shape, np.float16)
        else:
            if k <= 2 and init is None and not full.exists():
                init = initial_features(x, cols)
            if not k:
                write_selected(selected, (init, init), ids)
            elif full.exists():
                values = prepare.checked(full, full_shape, np.float32)
                write_selected(selected, values, ids)
                del values
            else:
                prev = prepare.checked(filename(k-1, "full"), full_shape, np.float32) if k >= 2 else None
                old = prepare.checked(filename(k-2, "full"), full_shape, np.float32) if k >= 3 else None
                if k == order:
                    q = np.empty((2, len(ids), d), dtype=np.float32)
                    propagate(get_graphs(), init, prev, old, k, ids, q, args.block, args.workers)
                    write_selected(selected, q, slice(None))
                    del q
                else:
                    tmp = full.with_suffix(".partial")
                    values = np.lib.format.open_memmap(tmp, "w+", np.float32, shape=full_shape)
                    propagate(get_graphs(), init, prev, old, k, None, values, args.block, args.workers)
                    values.flush()
                    del values
                    tmp.replace(full)
                    values = prepare.load(full)
                    write_selected(selected, values, ids)
                    del values
                del prev, old
            prepare.log(f"Committed feature columns {cols.start}:{cols.stop}, order {k}/{order}")
        if k == 2:
            init = None
        if k >= 3:
            filename(k-2, "full").unlink(missing_ok=True)
    for k in range(max(1, order - 2), order):
        filename(k, "full").unlink(missing_ok=True)


def run(args):
    data, out = args.data.resolve(), args.out.resolve()
    meta = json.loads((data / "metadata.json").read_text())
    if (meta["dataset"], meta["split"], meta["nodes"], meta["width"]) != (
            "ogbn-papers100M", "time", prepare.NODES, prepare.WIDTH):
        raise ValueError("Expected official papers100M features and time splits")
    x = prepare.checked(data / "x.npy", (meta["nodes"], meta["width"]), np.float32)
    split = [prepare.load(data / f"{name}.npy") for name in prepare.SPLITS]
    if any(a.dtype.kind not in "iu" or a.shape != (meta["splits"][s],) or not len(a)
           for a, s in zip(split, prepare.SPLITS)):
        raise ValueError("Invalid split rows")
    ids = np.sort(np.concatenate(split)).astype(np.int64)
    if ids[0] < 0 or ids[-1] >= len(x) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Split rows overlap or contain invalid IDs")
    cols = ranges(x.shape[1] + 1, args.columns)
    shape = (len(ids), 2, args.order + 1, x.shape[1] + 1)
    out.mkdir(exist_ok=True, parents=True)
    work = out / ".work"
    with prepare.exclusive(out / ".lock"):
        ident = dict(version=1, data=str(data), x_mtime_ns=(data/"x.npy").stat().st_mtime_ns,
                     queries_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                     order=args.order, columns=args.columns, raw_edges=meta["edges"])
        state = out / "state.json"
        if state.exists():
            recorded = json.loads(state.read_text())
            if any(recorded[k] != v for k, v in ident.items()):
                raise ValueError("Incompatible directed-feature run")
        elif any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Expected a fresh output directory")
        else:
            recorded = ident.copy()
            prepare.publish_json(state, recorded)
        published = out / "metadata.json"
        if not published.exists():
            work.mkdir(exist_ok=True)
            edge = args.edge
            if edge is None:
                edge = work / "edge.npy"
                if not edge.exists():
                    with ZipFile(args.archive) as z:
                        prepare.extract(z, "raw/data.npz", work / "data.npz")
                    with ZipFile(work / "data.npz") as raw:
                        prepare.extract(raw, "edge_index.npy", edge)
                (work / "data.npz").unlink(missing_ok=True)
            edge_sha = fingerprint(edge)
            if "edge_sha256" in recorded and recorded["edge_sha256"] != edge_sha:
                raise ValueError("The directed source edge file changed")
            recorded["edge_sha256"] = edge_sha
            prepare.publish_json(state, recorded)
            edges = prepare.load(edge)
            if edges.shape != (2, meta["edges"]):
                raise ValueError("Unexpected full-graph edge count")
            graphs = None
            def get_graphs():
                nonlocal graphs
                if graphs is None:
                    prepare.log("Building both normalized directed sparse operators")
                    graphs, stats = operators(edges, len(x), args.block)
                    prepare.publish_json(work / "graph.json", stats)
                return graphs

            for cs in cols:
                stripe(work, x, ids, cs, args.order, get_graphs, args)
            del edges, graphs
            tmp = out / "terms.partial"
            packed = np.lib.format.open_memmap(tmp, "w+", np.float16, shape=shape)
            for sl in ranges(len(ids), args.block):
                for cs in cols:
                    for k in range(args.order + 1):
                        table = prepare.load(work / f"{cs.start}-{k}-selected.npy")
                        packed[sl, :, k, cs] = table[sl]
            del table
            packed.flush()
            del packed
            tmp.replace(out / "terms.npy")
            prepare.save(out / "ids.npy", ids)
            prepare.publish_json(published, dict(**recorded, shape=shape, roles=["source", "target"],
                        operator="L-I=[[0,-P],[-P.T,0]]; P=Dout^-1/2*A*Din^-1/2",
                        graph=json.loads((work / "graph.json").read_text()), labels_read=False,
                        recurrence_dtype="float32", storage_dtype="float16"))
        prepare.checked(out / "terms.npy", shape, np.float16)
        if not np.array_equal(prepare.load(out / "ids.npy"), ids):
            raise ValueError("Published query IDs changed")
        if work.exists():
            for cs in cols:
                for k in range(args.order+1):
                    (work / f"{cs.start}-{k}-selected.npy").unlink(missing_ok=True)
            for name in ("graph.json", "edge.npy", "data.npz"):
                (work / name).unlink(missing_ok=True)
            work.rmdir()
        prepare.log(f"Published and verified {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--edge", type=Path, help="official extracted directed edge_index.npy")
    source.add_argument("--archive", type=Path, help="official papers100M-bin.zip")
    parser.add_argument("--order", type=int, choices=(4, 6), default=4)
    parser.add_argument("--columns", type=int, default=32, help="feature columns per restartable stripe")
    parser.add_argument("--block", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if min(args.block, args.columns, args.workers) < 1:
        parser.error("Worker, feature-column, and row-block counts must be positive")
    run(args)
