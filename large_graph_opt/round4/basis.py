"""Prepare a CPU-only rank-32 basis of 16 lowest and 16 highest Laplacian modes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import eigsh

from large_graph_opt.features import undirected_adjacency


K = 16
RANK = 2 * K
LIMIT = 1e-4
CLUSTER_GAP = 1e-8
# Original Roman archive recorded in roman_diagnostics/rank_controls.json.
ROMAN_HASHES = {
    "mixed": "a4aac78f70d55fd6836e8a5098c50db46465f96c676df993c4e438c1311c5e7b",
    "high": "2bbcca48628d71774e706df03b8e5c2e8abeef64c6585331a18cb43782b99490",
}
ROMAN_HIGH_GUARD = 1.9473636150360107  # 17th largest in the signed high.npz above.


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for piece in iter(lambda: stream.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def normalized_laplacian(edges, n):
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected an integer [E, 2] edge array")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Out-of-range endpoint")
    adjacency = undirected_adjacency(edges, n)
    degree = np.diff(adjacency.indptr)
    inverse = np.zeros(n, dtype=np.float64)
    np.divide(1, np.sqrt(degree), out=inverse, where=degree > 0)
    diagonal = diags(inverse, format="csr")
    return eye(n, format="csr") - diagonal @ adjacency @ diagonal, {
        "nodes": n, "raw_edges": len(edges), "undirected_edges": adjacency.nnz // 2,
        "isolated_nodes": int(np.count_nonzero(degree == 0)),
    }


def validate(matrix, values, vectors):
    if (values.shape != (RANK,) or vectors.shape != (matrix.shape[0], RANK)
            or values.dtype != np.float32 or vectors.dtype != np.float32):
        raise ValueError("Expected fp32 eigenpairs [32], [N, 32]")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 2 or np.any(np.diff(values) < 0):
        raise ValueError("Expected sorted normalized Laplacian eigenvalues in [0, 2]")
    basis = vectors.astype(np.float64)
    residuals = np.linalg.norm(matrix @ basis - basis * values, axis=0)
    gram_error = float(np.linalg.norm(basis.T @ basis - np.eye(RANK), ord=2))
    if not (residuals.max() < LIMIT and gram_error < LIMIT):
        raise ValueError(f"Invalid basis: max residual {residuals.max()}, Gram error {gram_error}")
    return dict(rank=RANK, eigenvalues=values.tolist(), residuals=residuals.tolist(),
                max_residual=float(residuals.max()), gram_error_2norm=gram_error)


def solve(matrix, which, seed):
    started = perf_counter()
    vals, vecs = eigsh(matrix, k=K + 1, which=which, ncv=min(65, matrix.shape[0]),
                       tol=1e-9, maxiter=20000,
                       v0=np.random.default_rng(seed).standard_normal(matrix.shape[0]))
    order = np.argsort(vals)
    return vals[order], vecs[:, order], perf_counter() - started


def high_modes(matrix, low, dataset, root, reference):
    if reference is not None:
        candidates = [reference]
    elif dataset == "roman-empire":
        candidates = [root / name for name in ("roman_mixed_ref.npz", "roman_high_ref.npz",
                                               "mixed.npz", "high.npz") if (root / name).is_file()]
    else:
        candidates = []
    for path in candidates:
        signature = digest(path)
        kind = next((key for key, h in ROMAN_HASHES.items() if h == signature), None)
        if dataset != "roman-empire" or kind is None:
            if reference is not None:
                raise ValueError(f"Reference is not a recognized Roman rank-control archive: {path}")
            continue
        with np.load(path, allow_pickle=False) as archive:
            e, u = archive["e"], archive["u"]
        validate(matrix, e, u)
        if kind == "mixed" and not (np.array_equal(e[:K], low[0][:K])
                                    and np.array_equal(u[:, :K], low[1][:, :K])):
            raise ValueError("Archived mixed basis and the training cache have different low modes")
        guard = ROMAN_HIGH_GUARD if kind == "mixed" else float(e[-K - 1])
        return e[-K:], u[:, -K:], float(e[-K]) - guard, dict(method="archived_" + kind, path=str(path),
                                               sha256=signature, new_solver_seconds=0.)
    e, u, seconds = solve(matrix, "LA", 42)
    return np.clip(e[1:], 0, 2).astype(np.float32), u[:, 1:].astype(np.float32), float(e[1] - e[0]), dict(
        method="scipy.sparse.linalg.eigsh", which="LA", k=K + 1, seed=42,
        ncv=min(65, matrix.shape[0]), tolerance=1e-9, maxiter=20000, new_solver_seconds=seconds)


def boundary(matrix, kept, gap, which):
    result = dict(absolute_gap=float(gap), near_degenerate=bool(gap <= CLUSTER_GAP))
    if result["near_degenerate"]:
        _, alternate, seconds = solve(matrix, which, 143)
        other = alternate[:, :K] if which == "SA" else alternate[:, -K:]
        q = np.linalg.qr(kept.astype(np.float64), mode="reduced")[0]
        singular = np.linalg.svd(q.T @ other, compute_uv=False).clip(0, 1)
        result.update(independent_seed=143, independent_solver_seconds=seconds,
                      projector_frobenius_delta=float(np.sqrt(2 * np.sum(1 - singular**2))),
                      max_principal_angle_degrees=float(np.degrees(np.arccos(singular.min()))))
    return result


def prepare(dataset, root, out, reference):
    import torch

    started = perf_counter()
    cache = root / "nofo_cache" / dataset / "graph.pt"
    edges = root / ("roman_empire.npz" if dataset == "roman-empire" else "arxiv_edges.npz")
    output = out / dataset
    inputs = dict(dataset=dataset, graph_cache_sha256=digest(cache), edges_sha256=digest(edges))
    if output.exists():
        record = json.loads((output / "diagnostics.json").read_text())
        if (any(record[key] != value for key, value in inputs.items())
                or digest(output / "mixed.npz") != record["mixed_sha256"]
                or (reference is not None and digest(reference) != record["high_source"].get("sha256"))):
            raise ValueError(f"Existing basis at {output} does not match its inputs or requested reference")
        return record
    e, u, x, _ = torch.load(cache, map_location="cpu", weights_only=True)
    low_e, low_u = e.numpy(), u.numpy()
    n = len(x)
    del e, u, x, _
    with np.load(edges, allow_pickle=False) as raw:
        matrix, graph = normalized_laplacian(raw["edges"], n)
    low_stats = validate(matrix, low_e, low_u)
    hi_e, hi_u, hi_gap, source = high_modes(matrix, (low_e, low_u), dataset, root, reference)
    if hi_e[0] <= low_e[-1]:
        raise ValueError("Expected disjoint lower and upper extreme modes")
    mixed_e = np.concatenate((low_e[:K], hi_e))
    mixed_u = np.ascontiguousarray(np.column_stack((low_u[:, :K], hi_u)))
    mixed_stats = validate(matrix, mixed_e, mixed_u)
    cuts = dict(low16=boundary(matrix, low_u[:, :K], float(low_e[K]) - float(low_e[K - 1]), "SA"),
                high16=boundary(matrix, hi_u, hi_gap, "LA"))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / dataset
        stage.mkdir()
        np.savez(stage / "mixed.npz", e=mixed_e, u=mixed_u)
        record = dict(**inputs, graph=graph, low32=low_stats, mixed=mixed_stats, high_source=source,
                      normalization="I - D^(-1/2) A D^(-1/2); binary undirected union without loops; isolated diagonal = 1",
                      dtype="float32", validation_dtype="float64", residual_and_gram_limit=LIMIT,
                      mixed_boundary=cuts, absolute_cluster_gap=CLUSTER_GAP,
                      mixed_sha256=digest(stage / "mixed.npz"), preparation_seconds=perf_counter() - started)
        (stage / "diagnostics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("roman-empire", "ogbn-arxiv"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, help="Parent of per-dataset output directories")
    parser.add_argument("--reference", type=Path, help="Archived Roman mixed.npz or high.npz")
    args = parser.parse_args()
    record = prepare(args.dataset, args.root, args.out or args.root / "round4_basis", args.reference)
    print(json.dumps({key: record[key] for key in ("dataset", "mixed_sha256", "high_source", "mixed_boundary",
                                                   "preparation_seconds")}), flush=True)


if __name__ == "__main__":
    main()
