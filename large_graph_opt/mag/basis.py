"""CPU randomized Rayleigh–Ritz basis for a symmetric nonnegative CSR adjacency."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = os.environ.get("MAG_BASIS_THREADS", "4")

import numpy as np
from scipy import sparse


ROWS = 32768
CUTOFF = 0.35
RESTART = 8


def row_blocks(count):
    for start in range(0, count, ROWS):
        yield slice(start, min(start + ROWS, count))


def cross_product(left, right):
    result = np.zeros((left.shape[1], right.shape[1]), dtype=np.float64)
    for rows in row_blocks(len(left)):
        a = left[rows].astype(np.float64, copy=False)
        b = a if left is right else right[rows].astype(np.float64, copy=False)
        result += a.T @ b
    return result


def orthonormalize(block):
    gram = cross_product(block, block)
    norms = np.sqrt(np.diag(gram))
    norms[norms == 0] = 1
    gram /= norms[:, None]
    gram /= norms[None, :]
    values, vectors = np.linalg.eigh(gram)
    # The entire Gram accumulation and the small eigenproblem use float64.
    keep = values > values[-1] * 1e-10
    if not np.any(keep):
        raise ValueError("The filtered trial subspace is numerically empty")
    transform = vectors[:, keep] / (norms[:, None] * np.sqrt(values[keep]))
    out = np.empty((len(block), int(keep.sum())), dtype=np.float32)
    for rows in row_blocks(len(block)):
        out[rows] = block[rows].astype(np.float64) @ transform
    return out


def normalized_adjacency(path):
    a = sparse.csr_matrix(sparse.load_npz(path), dtype=np.float64)
    if a.shape[0] != a.shape[1] or not a.shape[0]:
        raise ValueError("Expected a nonempty square adjacency")
    a.sum_duplicates()
    a.eliminate_zeros()
    if not np.isfinite(a.data).all() or np.any(a.data < 0) or (a != a.T).nnz:
        raise ValueError("Expected a finite, nonnegative, symmetric raw adjacency")
    degree = np.asarray(a.sum(axis=1)).ravel()
    active = degree > 0
    inverse = np.zeros_like(degree)
    inverse[active] = 1 / np.sqrt(degree[active])
    for rows in row_blocks(len(degree)):
        pointers = a.indptr[rows.start:rows.stop + 1]
        edges = slice(pointers[0], pointers[-1])
        a.data[edges] *= np.repeat(inverse[rows], np.diff(pointers)) * inverse[a.indices[edges]]
    return a, degree, active


def filtered_trial(matrix, degree, active, rank, iters, extra, seed):
    # Columns at the left use +S (low Laplacian); columns at the right use -S.
    nlow, nhigh = (rank + 1) // 2, rank // 2
    active_count = int(active.sum())
    low_width = min(active_count, nlow + extra)
    high_width = min(active_count, nhigh + extra) if nhigh else 0
    rng = np.random.default_rng(seed)
    current = rng.standard_normal((len(active), low_width + high_width), dtype=np.float32)
    current[~active] = 0
    current[:, 0] = np.sqrt(degree)
    for start in range(0, iters, RESTART):
        previous = None
        for step in range(min(RESTART, iters - start)):
            # T_j maps [-1, cutoff] into [-1, 1] and amplifies the desired tail.
            following = matrix @ current
            following[:, low_width:] *= -1
            scale = 1 if step == 0 else 2
            following *= (2 * scale) / (1 + CUTOFF)
            for rows in row_blocks(len(degree)):
                following[rows] += (scale * (1 - CUTOFF) / (1 + CUTOFF)) * current[rows]
            if previous is not None:
                following -= previous
            previous, current = current, following
        del previous, following
        if start + RESTART < iters:
            low = orthonormalize(current[:, :low_width])
            if high_width:
                high = orthonormalize(current[:, low_width:])
                current = np.column_stack((low, high))
                high_width = high.shape[1]
                del high
            else:
                current = low
            low_width = low.shape[1]
            del low
        print(f"Filtered {min(iters, start + RESTART)}/{iters} sparse block steps", flush=True)
    return orthonormalize(current)


def solve(matrix, degree, active, rank, iters, extra, seed):
    if rank < 1 or rank > active.sum() or iters < 0 or extra < 0 or seed < 0:
        raise ValueError("Require 1 <= rank <= nonisolated nodes and nonnegative iters, oversampling, seed")
    work = matrix.astype(np.float32)
    q = filtered_trial(work, degree, active, rank, iters, extra, seed)
    if q.shape[1] < rank:
        raise ValueError(f"Filtered trial subspace has dimension {q.shape[1]}, less than rank {rank}")
    # Project the original float64 operator. Block the sparse multiply along columns.
    projected = np.empty((q.shape[1], q.shape[1]), dtype=np.float64)
    del work
    for start in range(0, q.shape[1], 8):
        cols = slice(start, start + 8)
        sq = matrix @ q[:, cols].astype(np.float64)
        projected[:, cols] = cross_product(q, sq)
        del sq
    gram = cross_product(q, q)
    from scipy.linalg import eigh

    values, rotation = eigh(gram - 0.5 * (projected + projected.T), gram)
    low, high = (rank + 1) // 2, rank // 2
    selected = np.r_[np.arange(low), np.arange(len(values) - high, len(values))]
    raw = values[selected]
    if raw.min() < -1e-6 or raw.max() > 2 + 1e-6:
        raise ValueError(f"Ritz spectrum outside [0, 2]: {raw[[0,-1]]}")
    u = np.ascontiguousarray(q @ rotation[:, selected].astype(np.float32))
    # Fix individual signs for replay under the same numerical environment.
    for j in range(rank):
        peak = np.argmax(np.abs(u[:, j]))
        if u[peak, j] < 0:
            u[:, j] *= -1
    return np.clip(raw, 0, 2).astype(np.float32), u, q.shape[1]


def diagnostics(matrix, e, u):
    gram = cross_product(u, u)
    norms = np.empty(len(e), dtype=np.float64)
    for start in range(0, len(e), 8):
        cols = slice(start, start + 8)
        v = u[:, cols].astype(np.float64)
        residual = matrix @ v
        v *= 1 - e[cols].astype(np.float64)
        residual -= v
        norms[cols] = np.sqrt(np.einsum("ij,ij->j", residual, residual))
    error = float(np.linalg.norm(gram - np.eye(len(e)), ord=2))
    if not np.isfinite(norms).all() or not error < 1e-4:
        raise ValueError(f"Invalid basis: residuals {norms}, Gram error {error}")
    return dict(eigenvalues=e.tolist(), retained_spectral_range=[float(e.min()), float(e.max())],
                residuals=norms.tolist(), max_residual=float(norms.max()),
                mean_residual=float(norms.mean()), gram_error_2norm=error)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(adj, out, rank=32, iters=8, extra=4, seed=42):
    started = perf_counter()
    inputs = dict(adj_sha256=digest(adj), rank=rank, iters=iters, oversample_per_end=extra, seed=seed,
                  method="randomized Chebyshev filtered subspace + Rayleigh-Ritz v1",
                  filter_cutoff=CUTOFF, restart_interval=RESTART)
    if out.exists():
        record = json.loads((out / "diagnostics.json").read_text())
        if (any(record.get(k) != v for k, v in inputs.items()) or
                any(digest(out / f"{k}.npy") != record.get(f"{k}_sha256") for k in ("e", "u"))):
            raise ValueError(f"Existing output at {out} differs from requested inputs or recorded hashes")
        return record
    matrix, degree, active = normalized_adjacency(adj)
    loaded = perf_counter()
    print(f"Solving rank {rank} on {len(active)} nodes, {matrix.nnz} adjacency entries", flush=True)
    e, u, width = solve(matrix, degree, active, rank, iters, extra, seed)
    solved = perf_counter()
    stats = diagnostics(matrix, e, u)
    validated = perf_counter()
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "basis"
        stage.mkdir()
        np.save(stage / "e.npy", e, allow_pickle=False)
        np.save(stage / "u.npy", u, allow_pickle=False)
        record = dict(**inputs, **stats, adjacency_path=str(adj.resolve()), nodes=len(active),
                      adjacency_nnz=matrix.nnz, isolated_nodes=int((~active).sum()),
                      normalization="L=I-D^(-1/2) A D^(-1/2); inverse=0 on isolates, isolated diagonal=1",
                      isolate_basis_rows="zero", low_modes=(rank + 1) // 2, high_modes=rank // 2,
                      trial_dimension=width, eigenpair_status="approximate Ritz pairs; fixed iteration budget",
                      validation="absolute column 2-norms of L U - U diag(e) on saved fp32 pairs, computed in fp64",
                      load_seconds=loaded-started, solve_seconds=solved-loaded, validate_seconds=validated-solved,
                      e_sha256=digest(stage / "e.npy"), u_sha256=digest(stage / "u.npy"),
                      preparation_seconds=perf_counter()-started)
        (stage / "diagnostics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adj", required=True, type=Path, help="Raw symmetric adjacency in SciPy sparse NPZ format")
    parser.add_argument("--out", required=True, type=Path, help="Dedicated output directory for e.npy, u.npy, diagnostics.json")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--iters", type=int, default=8, help="Number of sparse Chebyshev filtering steps")
    parser.add_argument("--oversample", type=int, default=4, help="Extra trial vectors per requested spectral end")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    record = prepare(args.adj, args.out, args.rank, args.iters, args.oversample, args.seed)
    print(json.dumps({k: record[k] for k in ("rank", "retained_spectral_range", "max_residual", "gram_error_2norm", "preparation_seconds")}), flush=True)


if __name__ == "__main__":
    main()
