"""Cache T_m(L-I)[X,1] for the original MAG filter and affine input encoder."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy import sparse


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def check_source(meta, x_sha, adj_sha):
    if (meta["dataset"], meta["release"], meta["split"], meta["num_classes"]) != ("ogbn-mag", 2, "time", 349):
        raise ValueError("Expected the official attribute-only MAG v2 time-split cache")
    if any(k in meta for k in ("supervision", "typed_classes", "class_tokens", "distillation", "temporal")):
        raise ValueError("Expected a training-standardized attribute-only feature view")
    split = meta["splits"]["train"]
    if "paper_input" in meta:
        view = meta["paper_input"]
        permitted = {"raw": ["x"], "cite": ["x", "cite_in", "cite_out"],
                     "cite-author": ["x", "cite_in", "cite_out", "pap"],
                     "all-relations": ["x", "cite_in", "cite_out", "pap", "paiap", "pfp"]}
        channels = permitted.get(view["mode"])
        source = view["input_sha256"]
        allowed = {"metadata.json", "train.npy", "full/adj.npz", "full/x.npy",
                   *("paper/" + k + ".npy" for k in channels or [])}
        if (not channels or view["channels"] != channels or view["labels_opened"] != []
                or view["trainable_preprocessing_parameters"] != 0 or not set(source) <= allowed
                or source["train.npy"] != split["ids_sha256"] or view["fit_rows"]["paper"] != split["count"]
                or x_sha != view["feature_sha256"] or x_sha != view["output_sha256"]["full/x.npy"]
                or adj_sha != view["adj_sha256"] or adj_sha != source["full/adj.npz"]):
            raise ValueError("Paper feature provenance or graph fingerprint failed")
        return dict(kind="paper_input", mode=view["mode"], projection=view["projection"],
                    normalization=view["normalization"], channels=channels)
    if "standardization" in meta:
        view = meta["standardization"]
        source = view["source_sha256"]
        if (set(source) != {"metadata.json", "train.npy", "full/x.npy"} or source["train.npy"] != split["ids_sha256"]
                or view["fit_rows"] != "official training papers" or view["fit_count"] != split["count"]
                or view["view"] != "full" or view["output_sha256"]["full/x.npy"] != x_sha):
            raise ValueError("Historical train-only attribute standardization differs")
        return dict(kind="historical_standardization", mode="raw", normalization="train", channels=["x"])
    raise ValueError("Unrecognized feature producer; expected mag_paper/input.py or mag/training_standardization.py")


def graph_blocks(matrix, size):
    """CSR blocks share edge lists. Convert the original unit weights to L-I in-place."""
    degree = np.diff(matrix.indptr)
    inverse = 1 / np.sqrt(np.maximum(degree, 1).astype(np.float32))
    parts = []
    for start in range(0, matrix.shape[0], size):
        stop = min(start + size, matrix.shape[0])
        rows = slice(start, stop)
        ptr = matrix.indptr[start:stop + 1]
        edges = slice(ptr[0], ptr[-1])
        columns = matrix.indices[edges]
        values = matrix.data[edges]
        if not np.all(values == 1):
            raise ValueError("Expected the original binary MAG union graph")
        values[:] = -np.repeat(inverse[rows], degree[rows]) * inverse[columns]
        block = sparse.csr_matrix((values, columns, ptr - ptr[0]), shape=(stop - start, matrix.shape[1]), copy=False)
        parts.append((rows, block))
    return parts


def write_half(dest, value):
    if not np.isfinite(value).all() or np.max(np.abs(value), initial=0.) > 65504:
        raise ValueError("Nonfinite or overflowing Chebyshev feature")
    dest[:] = value


def build(args, out):
    started = monotonic()
    data = args.data
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    x_path, adjacency = data / "full/x.npy", data / "full/adj.npz"
    x_sha, adj_sha = sha(x_path), sha(adjacency)
    provenance = check_source(meta, x_sha, adj_sha)
    x = np.load(x_path, mmap_mode="r", allow_pickle=False)
    graph = sparse.load_npz(adjacency).tocsr().astype(np.float32, copy=False)
    n, width = x.shape
    if (x.dtype != np.float32 or (n, width) != (sum(meta["num_nodes_by_type"].values()), meta["feature_width"])
            or graph.shape != (n, n) or (n, graph.nnz) != (meta["views"]["full"]["nodes"], meta["views"]["full"]["nnz"])
            or np.any(graph.diagonal())):
        raise ValueError("Unexpected full-graph MAG features, dimensions or topology")
    parts = graph_blocks(graph, args.row_block)
    sample = np.unique(np.r_[np.linspace(0, n - 1, min(128, n), dtype=int),
                             np.argmax(np.diff(graph.indptr)), list(meta["offsets"].values())])
    subset = graph[sample]
    shape = (n, args.order + 1, width + 1)
    bank = np.lib.format.open_memmap(out / "cheb.npy", mode="w+", dtype=np.float16, shape=shape)
    current = np.empty((n, width + 1), np.float32)
    other = np.empty_like(current) if args.order else None
    for rows, _ in parts:
        current[rows, :-1] = x[rows]
        current[rows, -1] = 1.
        write_half(bank[rows, 0], current[rows])
    if not np.array_equal(bank[sample, 0, :-1], x[sample].astype(np.float16)) or not (bank[sample, 0, -1] == 1).all():
        raise ValueError("Invalid zeroth Chebyshev order")
    timings = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in range(1, args.order + 1):
            tick = monotonic()
            # other stores T_(k-2) at the start of each block and is overwritten
            # only after that block has consumed it. All neighbors read current.
            def step(part):
                rows, matrix = part
                value = matrix @ current
                if k > 1:
                    value *= 2
                    value -= other[rows]
                write_half(bank[rows, k], value)
                other[rows] = value

            expected = subset @ current
            if k > 1:
                expected = 2 * expected - other[sample]
            for _ in pool.map(step, parts):
                pass
            if not np.array_equal(bank[sample, k], expected.astype(np.float16)):
                raise ValueError(f"Saved recurrence disagrees on verification rows at order {k}")
            current, other = other, current
            timings.append(monotonic() - tick)
            print(f"Order {k}/{args.order} complete in {timings[-1]:.2f}s", flush=True)
    bank.flush()
    del current, other, bank
    result = dict(nodes=n, width=width, order=args.order, shape=shape, graph_nnz=int(graph.nnz),
                  adj_sha256=adj_sha, x_sha256=x_sha, data_metadata_sha256=sha(data / "metadata.json"),
                  cheb_sha256=sha(out / "cheb.npy"), channels="[T_m(L-I) X, T_m(L-I) 1]",
                  operator="L-I = -D^-1/2 A D^-1/2 with the original binary graph, zero row on isolates",
                  storage_dtype="float16", recurrence_dtype="float32", source=provenance, labels_opened=[],
                  workers=args.workers, row_block=args.row_block, order_seconds=timings,
                  verified_rows=len(sample), verification="All orders recomputed for a fixed subset in FP32 "
                  "and compared exactly after FP16 conversion", elapsed_seconds=monotonic() - started)
    (out / "metadata.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--row-block", type=int, default=4096)
    args = parser.parse_args()
    args.data, args.out = args.data.resolve(strict=True), args.out.absolute()
    if (args.order < 0 or min(args.workers, args.row_block) < 1 or args.out.exists() or args.out.is_symlink()
            or args.data in args.out.resolve().parents):
        parser.error("Choose a new output outside the source, a nonnegative order and positive worker/block sizes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=args.out.name + "-") as work:
        stage = Path(work) / "bank"
        stage.mkdir()
        build(args, stage)
        stage.rename(args.out)
    print("Published", args.out, flush=True)


if __name__ == "__main__":
    main()
