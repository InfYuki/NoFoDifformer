"""Prepare CPU tensors and official splits for truncated-spectrum node classification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# BLAS reads these variables at library initialization, before the first solve.
if __name__ == "__main__":
    thread_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    thread_parser.add_argument("--threads", type=int, default=1)
    bootstrap_args, _ = thread_parser.parse_known_args()
    if bootstrap_args.threads < 1:
        thread_parser.error("--threads must be positive")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(bootstrap_args.threads)

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
import torch


PARTS = ("train", "valid", "test")


def roman_data(root):
    paths = [root] if root.is_file() else [
        base / name
        for base in (root, root / "roman-empire", root / "roman_empire")
        for name in ("roman_empire.npz", "roman-empire.npz")
    ]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Cannot find roman_empire.npz under {root}")
    splits = {}
    with np.load(path, allow_pickle=False) as raw:
        x = raw["node_features"]
        y = raw["node_labels"]
        edges = raw["edges"]
        for part, key in zip(PARTS, ("train_masks", "val_masks", "test_masks")):
            masks = raw[key]
            if masks.shape != (10, x.shape[0]) or not np.isin(masks, [0, 1]).all():
                raise ValueError(f"Invalid official Roman-empire masks in {key}")
            for i, mask in enumerate(masks):
                splits[f"{part}_{i}"] = np.flatnonzero(mask).astype(np.int64)
    return x, y, edges, splits, [path], "10 official fixed mask splits"


def csv_path(folder, name):
    for suffix in (".csv.gz", ".csv"):
        path = folder / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot find {name}.csv[.gz] under {folder}")


def arxiv_data(root):
    candidates = (root, root.parent if root.name == "raw" else root,
                  root / "arxiv", root / "ogbn_arxiv", root / "ogbn-arxiv")
    dataset = next((p for p in candidates if (p / "raw").is_dir()
                    and (p / "split" / "time").is_dir()), None)
    if dataset is None:
        raise FileNotFoundError(f"Cannot find ogbn-arxiv raw/ and split/time/ under {root}")
    sources = []

    def read(folder, name, dtype):
        path = csv_path(folder, name)
        sources.append(path)
        return pd.read_csv(path, header=None, dtype=dtype).to_numpy(copy=False)

    raw = dataset / "raw"
    x = read(raw, "node-feat", np.float32)
    y = read(raw, "node-label", np.int64)
    edges = read(raw, "edge", np.int64)
    splits = {f"{p}_0": read(dataset / "split" / "time", p, np.int64).reshape(-1)
              for p in PARTS}
    if (raw / "node_year.csv.gz").exists() or (raw / "node_year.csv").exists():
        year = read(raw, "node_year", np.int64).reshape(-1)
        if len(year) != len(x):
            raise ValueError("Invalid ogbn-arxiv publication years")
        for part, mask in zip(PARTS, (year <= 2017, year == 2018, year >= 2019)):
            if not np.array_equal(np.sort(splits[f"{part}_0"]), np.flatnonzero(mask)):
                raise ValueError(f"Official {part} indices disagree with publication years")
    return x, y, edges, splits, sources, "OGB official time split"


def validate_inputs(x, y, splits):
    n = len(x)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a finite node-feature matrix")
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.min(y) < 0:
        raise ValueError("Expected a nonnegative integer class ID for every node")
    counts = []
    for i in range(len(splits) // 3):
        parts = [splits[f"{p}_{i}"] for p in PARTS]
        if any(a.ndim != 1 or a.dtype.kind not in "iu" or not len(a) for a in parts):
            raise ValueError(f"Invalid node indices in split {i}")
        if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(n)):
            raise ValueError(f"Split {i} must cover each node exactly once")
        counts.append(dict(zip(PARTS, map(len, parts))))
    return counts


def laplacian(edges, n):
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected an integer edge list with shape [E, 2]")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("An edge endpoint is outside the node range")
    source, dest = edges.T
    off_diagonal = source != dest
    a = sparse.csr_matrix((np.ones(np.count_nonzero(off_diagonal), dtype=np.bool_),
                           (source[off_diagonal], dest[off_diagonal])),
                          shape=(n, n))
    a = a.maximum(a.T).tocsr()
    degree = np.diff(a.indptr)
    invsqrt = np.zeros(n, dtype=np.float64)
    active = degree > 0
    invsqrt[active] = 1.0 / np.sqrt(degree[active])
    d = sparse.diags(invsqrt, format="csr")
    matrix = sparse.eye(n, format="csr") - d @ a @ d
    return matrix, {"raw_edges": len(edges), "undirected_edges": a.nnz // 2,
                    "isolated_nodes": int((~active).sum())}


def spectrum(matrix, args):
    n = matrix.shape[0]
    k = args.rank
    ncv = args.ncv or min(n - 1, max(2 * k + 1, 32))
    if not 0 < k < ncv < n:
        raise ValueError("Require 0 < rank < ncv < number of nodes")
    # ARPACK stores the Krylov basis, Ritz vectors, work arrays and final vectors.
    budget = args.workspace_mib * 1024**2
    estimate = 8 * (n * (ncv + 3 * k + 6) + 3 * ncv**2)
    if estimate > budget:
        raise ValueError(f"Estimated eigensolver workspace exceeds {args.workspace_mib} MiB")
    options = {"which": "SA"}
    method = "smallest algebraic"
    # Roman-empire has long, almost chain-like components. Bound sparse LU fill
    # by the natural bandwidth before using shift-invert on this dataset.
    if args.dataset == "roman-empire" and matrix.nnz:
        row, col = matrix.nonzero()
        bandwidth = int(np.max(np.abs(row - col)))
        del row, col
        if bandwidth < 256 and estimate + 48 * n * (bandwidth + 1) <= budget:
            shift = -1e-7
            shifted = (matrix - shift * sparse.eye(n, format="csr")).tocsc()
            lu = splu(shifted, permc_spec="NATURAL", diag_pivot_thresh=0,
                      options={"SymmetricMode": True})
            del shifted
            inverse = LinearOperator(matrix.shape, matvec=lu.solve, dtype=np.float64)
            options = {"sigma": shift, "which": "LM", "OPinv": inverse}
            method = f"shift-invert, sigma={shift:g}, natural ordering"
    print(f"Computing {k} low modes for {n} nodes ({method}, ncv={ncv})", flush=True)
    v0 = np.random.default_rng(args.seed).standard_normal(n)
    e, u = eigsh(matrix, k=k, ncv=ncv, v0=v0, tol=args.tol,
                 maxiter=args.maxiter, **options)
    order = np.argsort(e)
    e = np.asarray(e[order], dtype=np.float32)
    u = np.asarray(u[:, order], dtype=np.float32, order="C")
    if np.min(e) < -args.residual_tol or np.max(e) > 2 + args.residual_tol:
        raise ValueError("Computed eigenvalues lie outside the normalized Laplacian spectrum")
    np.clip(e, 0, 2, out=e)
    # Measure the residual of each saved float32 mode, with float64 accumulation.
    residuals = []
    gram = np.zeros((k, k), dtype=np.float64)
    for j in range(k):
        vec = u[:, j].astype(np.float64)
        residuals.append(float(np.linalg.norm(matrix @ vec - float(e[j]) * vec)))
    for start in range(0, n, 8192):
        block = u[start:start + 8192].astype(np.float64)
        gram += block.T @ block
    gram_error = float(np.linalg.norm(gram - np.eye(k), ord=2))
    if not np.isfinite(residuals).all() or max(residuals) > args.residual_tol:
        raise RuntimeError(f"Absolute eigenpair residual validation failed: {max(residuals):g}")
    if not np.isfinite(gram_error) or gram_error > 1e-4:
        raise RuntimeError(f"Eigenvector orthogonality validation failed: {gram_error:g}")
    info = {"solver": "scipy.sparse.linalg.eigsh", "method": method, "rank": k,
            "ncv": ncv, "tol": args.tol, "maxiter": args.maxiter, "seed": args.seed,
            "workspace_budget_mib": args.workspace_mib, "blas_threads": args.threads,
            "eigenvalue_range": [float(e.min()), float(e.max())],
            "max_residual": max(residuals), "absolute_residuals": residuals,
            "residual_limit": args.residual_tol, "orthogonality_error_2norm": gram_error,
            "orthogonality_limit": 1e-4}
    return e, u, info


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("roman-empire", "ogbn-arxiv"), required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--ncv", type=int)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--residual-tol", type=float, default=1e-4)
    parser.add_argument("--maxiter", type=int, default=20000)
    parser.add_argument("--workspace-mib", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (not 0 < args.tol < 1 or not 0 < args.residual_tol < 1
            or min(args.maxiter, args.workspace_mib, args.threads) < 1):
        parser.error("Expected positive tolerances below 1 and positive resource limits")
    target = args.output_root / args.dataset
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    read = roman_data if args.dataset == "roman-empire" else arxiv_data
    x, y, edges, splits, sources, protocol = read(args.raw_root)
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y.reshape(-1))
    counts = validate_inputs(x, y, splits)
    matrix, graph_info = laplacian(edges, len(y))
    del edges
    e, u, eig_info = spectrum(matrix, args)
    del matrix
    metadata = {"dataset": args.dataset, "num_nodes": len(y), "num_features": x.shape[1],
                "num_classes": len(np.unique(y)), "rank": args.rank, **graph_info,
                "adjacency": "binary undirected union; self-loops removed",
                "laplacian": "I - D^(-1/2) A D^(-1/2); isolated node diagonal is one",
                "spectrum": eig_info, "split_protocol": protocol, "splits": counts,
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                             "torch": str(torch.__version__)},
                "sources": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in sources]}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        torch.save(tuple(torch.from_numpy(np.require(a, requirements=["W"]))
                         for a in (e, u, x, y.astype(np.int64, copy=False))),
                   stage / "graph.pt")
        np.savez_compressed(stage / "splits.npz", **splits)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)
                                             + "\n", encoding="utf-8")
        stage.rename(target)
    print(f"Published {target}: rank={args.rank}, max residual={eig_info['max_residual']:.3g}",
          flush=True)


if __name__ == "__main__":
    main()
