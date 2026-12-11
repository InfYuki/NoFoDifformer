"""Build leave-one-out train-label spectral inputs from the official time split.

Let G=L-I=-P for the symmetric, binary graph without self-loops. For each
query i, use Y with row i zeroed. T0 gives zero at i; the two saved channels
are (G Y)_i and 2*(G^2 Y)_i after that exclusion. The source coefficient for
node i is removed before multiplying by labels, even for finite precision.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import prepare


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def splits(data, meta):
    rows = [prepare.load(data / f"{s}.npy") for s in prepare.SPLITS]
    if any(a.dtype.kind not in "iu" or a.shape != (meta["splits"][s],) or not len(a)
           for a, s in zip(rows, prepare.SPLITS)):
        raise ValueError("Invalid official split IDs")
    ids = np.sort(np.concatenate(rows)).astype(np.int64)
    if ids[0] < 0 or ids[-1] >= meta["nodes"] or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Duplicate or out-of-range official IDs")
    labels = prepare.load(data / "y_train.npy")
    train = rows[0]
    if (labels.dtype.kind not in "iu" or labels.shape != train.shape
            or labels.min() < 0 or labels.max() >= meta["num_classes"]):
        raise ValueError("Invalid official training labels")
    # Columns in G[:,train] follow the original order of the training split.
    own = np.full(len(ids), -1, np.int32)
    own[np.searchsorted(ids, train)] = np.arange(len(train), dtype=np.int32)
    return ids, train, labels, own


class LabelTerms:
    def __init__(self, graph, train, labels, classes, max_walks):
        self.graph = graph
        # Reuse symmetry to copy just the train-incident edges. Slicing columns
        # of the entire graph separately for each batch would repeatedly scan it.
        self.train_edges = graph[train].T.tocsr()
        self.train_degree = np.diff(self.train_edges.indptr)
        self.labels = sparse.csr_matrix((np.ones(len(train), np.float32),
                                         (np.arange(len(train)), labels)),
                                        shape=(len(train), classes))
        self.max_walks = max_walks

    def rows(self, ids, own):
        g = self.graph[ids]
        direct = self.train_edges[ids]
        # No self-edge exists. Reject an inconsistent source graph explicitly.
        train_queries = np.flatnonzero(own >= 0)
        if len(train_queries) and np.any(direct[train_queries, own[train_queries]]):
            raise ValueError("Self-edge in symmetric graph")
        values = np.empty((len(ids), 2, self.labels.shape[1]), np.float32)
        values[:, 0] = (direct @ self.labels).toarray()
        # Bound the two-hop sparse product by the number of two-step walks.
        # For an exceptional single hub, at most len(train) columns can survive.
        prefix = np.empty(len(g.indices) + 1, np.int64)
        prefix[0] = 0
        np.cumsum(self.train_degree[g.indices], dtype=np.int64, out=prefix[1:])
        row_prefix = prefix[g.indptr]
        lo = 0
        while lo < len(ids):
            hi = np.searchsorted(row_prefix, row_prefix[lo] + self.max_walks, side="right") - 1
            hi = max(lo + 1, int(hi))
            weight = g[lo:hi] @ self.train_edges
            # Positive two-hop coefficients get zeroed BEFORE any label mixing.
            # This also handles paths through neighbors of very high degree.
            for local in np.flatnonzero(own[lo:hi] >= 0):
                s = slice(weight.indptr[local], weight.indptr[local + 1])
                weight.data[s][weight.indices[s] == own[lo+local]] = 0
            values[lo:hi, 1] = 2 * (weight @ self.labels).toarray()
            lo = hi
        with np.errstate(over="raise", invalid="raise"):
            result = values.astype(np.float16)
        if not np.isfinite(result).all():
            raise FloatingPointError("Invalid stored label term")
        return result


def run(args):
    data, out, edge = args.data.resolve(), args.out.resolve(), args.edge.resolve()
    meta = json.loads((data / "metadata.json").read_text())
    if (meta["dataset"], meta["split"], meta["nodes"], meta["edges"], meta["num_classes"]) != (
            "ogbn-papers100M", "time", prepare.NODES, prepare.EDGES, prepare.CLASSES):
        raise ValueError("Expected official papers100M time split")
    ids, train, labels, own = splits(data, meta)
    shape = (len(ids), 2, meta["num_classes"])
    out.mkdir(parents=True, exist_ok=True)
    with prepare.exclusive(out / ".lock"):
        files = ["train.npy", "y_train.npy", "valid.npy", "test.npy"]
        identity = dict(version=1, input_sha256={f: file_hash(data/f) for f in files},
                        query_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                        raw_edges_sha256=file_hash(edge))
        state = out / "state.json"
        if state.exists() and json.loads(state.read_text()) != identity:
            raise ValueError("Cache inputs have changed")
        if not state.exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Expected a fresh output directory")
        prepare.publish_json(state, identity)
        published = out / "metadata.json"
        progress = out / "progress.json"
        if not published.exists():
            done = json.loads(progress.read_text())["rows"] if progress.exists() else 0
            partial = out / "terms.partial"
            final = out / "terms.npy"
            if not 0 <= done <= len(ids):
                raise ValueError("Invalid row checkpoint")
            if done < len(ids):
                parts = [slice(i, min(i + 65536, meta["nodes"])) for i in range(0, meta["nodes"], 65536)]
                graph, stats = prepare.normalized_graph(edge, parts)
                if stats != meta["graph"]:
                    raise ValueError("Graph statistics disagree with the model graph")
                prepare.publish_json(out / "graph.json", stats)
                kernel = LabelTerms(graph, train, labels, meta["num_classes"], args.max_walks)
                if done:
                    prepare.checked(partial, shape, np.float16)
                dest = np.lib.format.open_memmap(partial, "r+" if done else "w+", np.float16, shape=shape)
                def compute(sl):
                    return sl, kernel.rows(ids[sl], own[sl])

                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for start in range(done, len(ids), args.checkpoint_rows):
                        end = min(start + args.checkpoint_rows, len(ids))
                        batches = (slice(i, min(i+args.block, end)) for i in range(start, end, args.block))
                        for sl, values in pool.map(compute, batches):
                            dest[sl] = values
                        dest.flush()
                        prepare.publish_json(progress, dict(rows=end))
                        prepare.log(f"Committed leave-one-out rows {end:,}/{len(ids):,}")
                del dest
            if partial.exists():
                prepare.checked(partial, shape, np.float16)
                partial.replace(final)
            prepare.checked(final, shape, np.float16)
            prepare.save(out / "ids.npy", ids)
            prepare.publish_json(published, dict(**identity, shape=shape,
                 split="official time", label_source="official training labels only",
                 operator="G=L-I=-D^-1/2 A D^-1/2; symmetric, binary, no self-loops",
                 orders=[1, 2], self_exclusion="zero own two-hop column before class aggregation; G_ii=0",
                 formula="T1=(G Y)_i; T2=2*((G G Y)_i-(G G)_ii Y_i); T0=0",
                 graph=json.loads((out / "graph.json").read_text()),
                 recurrence_dtype="float32", storage_dtype="float16"))
        prepare.checked(out / "terms.npy", shape, np.float16)
        if not np.array_equal(prepare.load(out / "ids.npy"), ids):
            raise ValueError("Published query IDs changed")
        progress.unlink(missing_ok=True)
        (out / "graph.json").unlink(missing_ok=True)
        prepare.log(f"Verified {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "edge", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--max-walks", type=int, default=4_000_000)
    p.add_argument("--checkpoint-rows", type=int, default=16384)
    args = p.parse_args()
    if min(args.workers, args.block, args.max_walks, args.checkpoint_rows) < 1:
        p.error("Positive worker count and batch limits required")
    run(args)
