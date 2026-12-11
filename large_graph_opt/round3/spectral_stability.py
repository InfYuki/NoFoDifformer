"""Recompute and compare rank-32 spaces and frozen validation predictions on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch

from large_graph_opt.features import degree_features, undirected_adjacency
from large_graph_opt.round3.operators import install, shared_response


RANK = 32


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recompute(laplacian, seed, tolerance, args):
    started = perf_counter()
    options = {"sigma": -1e-8, "which": "LM"} if args.shift_invert else {"which": "SA"}
    values, vectors = eigsh(
        laplacian, k=RANK + 1, v0=np.random.default_rng(seed).standard_normal(laplacian.shape[0]),
        tol=tolerance, maxiter=args.maxiter, ncv=args.ncv, **options,
    )
    order = values.argsort()
    return values[order], vectors[:, order], perf_counter() - started


def spectrum_stats(laplacian, values, vectors, cluster_tol):
    residual = np.linalg.norm(laplacian @ vectors - vectors * values, axis=0)
    gaps = np.diff(values)
    result = dict(
        eigenvalues=values.tolist(), residual_norms=residual.tolist(), max_residual=float(residual.max()),
        gaps=gaps.tolist(), near_degenerate_after_mode=(np.flatnonzero(gaps <= cluster_tol) + 1).tolist(),
        orthogonality_error=float(np.linalg.norm(vectors.T @ vectors - np.eye(len(values)))),
    )
    if len(values) > RANK:
        result.update(boundary_gap=float(gaps[RANK - 1]), cuts_cluster=bool(gaps[RANK - 1] <= cluster_tol))
    return result


def compare(left, right):
    values_left, basis_left, predictions_left = left
    values_right, basis_right, predictions_right = right
    q_left = np.linalg.qr(basis_left, mode="reduced")[0]
    q_right = np.linalg.qr(basis_right, mode="reduced")[0]
    singular = np.linalg.svd(q_left.T @ q_right, compute_uv=False).clip(0, 1)
    angles = np.arccos(singular)
    return dict(
        max_eigenvalue_delta=float(np.max(abs(values_left - values_right))),
        principal_angles_degrees=np.degrees(angles).tolist(),
        projection_frobenius_delta=float(np.sqrt(2 * np.sum(1 - singular**2))),
        frozen={
            mode: dict(
                response_max_delta=float((response - predictions_right[mode][0]).abs().max()),
                logits_max_delta=float((logits - predictions_right[mode][1]).abs().max()),
                logits_rms_delta=float((logits - predictions_right[mode][1]).square().mean().sqrt()),
                prediction_changes=int((logits.argmax(1) != predictions_right[mode][1].argmax(1)).sum()),
            )
            for mode, (response, logits) in predictions_left.items()
        },
    )


def run(args):
    from scripts.official_data import load_official_data, official_split_id
    from scripts.train import build_training_model

    torch.set_num_threads(args.threads)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset = state["dataset"]
    split = official_split_id(dataset, state["split"], 0)
    (e, u, x, y), (fit, valid, _) = load_official_data(dataset, args.root / "nofo_cache", split)
    if e.numel() < RANK or u.shape[1] < RANK:
        raise ValueError("Expected at least 32 cached modes")
    with np.load(args.edges) as raw:
        graph = undirected_adjacency(raw["edges"], len(x))
    degree = np.diff(graph.indptr)
    inverse = np.zeros(len(x), dtype=np.float64)
    np.divide(1, np.sqrt(degree), out=inverse, where=degree > 0)
    diagonal = sp.diags(inverse, format="csr")
    laplacian = sp.eye(len(x), format="csr") - diagonal @ graph @ diagonal
    if state.get("hops", 0) or state.get("completion", 0) or state.get("independent", False):
        raise ValueError("Expected a locked full-band, shared-block baseline checkpoint")
    if state.get("structural", False):
        x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
    if state.get("standardize", False):
        x = (x - x[fit].mean(0)) / x[fit].std(0).clamp_min(1e-6)
    classes = {"roman-empire": 18, "ogbn-arxiv": 40}[dataset]
    models = {}
    for mode in ("baseline", "s3"):
        model = build_training_model(SimpleNamespace(**state["model"]), classes, x.size(1), torch.device("cpu"))
        model.load_state_dict(state["weights"])
        install(model, args.edges, len(x), "cpu", mode)
        models[mode] = model.eval()

    @torch.no_grad()
    def evaluate(values, vectors):
        points = torch.as_tensor(values[:RANK], dtype=e.dtype)
        basis = torch.as_tensor(vectors[:, :RANK], dtype=u.dtype)
        return {
            mode: (shared_response(model, points, mode), model(points, basis, x)[valid])
            for mode, model in models.items()
        }

    cache_values = e.flatten()[:RANK].double().numpy()
    cache_vectors = u[:, :RANK].double().numpy()
    snapshots = {"cache": (cache_values, cache_vectors, evaluate(cache_values, cache_vectors))}
    reports = {"cache": spectrum_stats(laplacian, cache_values, cache_vectors, args.cluster_tol)}
    for name, seed, tolerance in zip(("recompute", "tighter"), args.seeds, args.tolerances, strict=True):
        values, vectors, seconds = recompute(laplacian, seed, tolerance, args)
        reports[name] = spectrum_stats(laplacian, values, vectors, args.cluster_tol)
        reports[name].update(seed=seed, tolerance=tolerance, solver_seconds=seconds)
        snapshots[name] = (values[:RANK], vectors[:, :RANK], evaluate(values, vectors))
    comparisons = {
        f"{left}_vs_{right}": compare(snapshots[left], snapshots[right])
        for left, right in (("cache", "recompute"), ("cache", "tighter"), ("recompute", "tighter"))
    }
    return dict(
        dataset=dataset, split=state["split"], validation_nodes=len(valid), rank=RANK,
        solver="eigsh_shift_invert" if args.shift_invert else "eigsh_smallest_algebraic",
        cluster_absolute_gap=args.cluster_tol, checkpoint_sha256=sha256(args.checkpoint),
        edges_sha256=sha256(args.edges),
        cache_modes_sha256=hashlib.sha256(cache_values.tobytes() + cache_vectors.tobytes()).hexdigest(),
        spectra=reports, comparisons=comparisons,
        rank_policy="retain rank for diagnostic comparison only; flag any boundary cluster",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--edges", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", nargs=2, default=(142, 143), type=int)
    parser.add_argument("--tolerances", nargs=2, default=(1e-8, 1e-11), type=float)
    parser.add_argument("--ncv", default=96, type=int)
    parser.add_argument("--maxiter", default=20000, type=int)
    parser.add_argument("--cluster-tol", default=1e-8, type=float)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--shift-invert", action="store_true", help="Use sparse LU, intended for Roman.")
    args = parser.parse_args()
    if args.seeds[0] == args.seeds[1] or not 0 < args.tolerances[1] < args.tolerances[0]:
        parser.error("Provide two different seeds and a strictly tighter second tolerance.")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
