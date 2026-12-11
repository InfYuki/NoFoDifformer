"""Create rank-matched low/high controls for the Roman-empire cached Laplacian."""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, required=True)
parser.add_argument("--dataset-root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.project))
from scripts.prepare_large_graphs import laplacian, sha256

source = args.dataset_root / "roman_empire.npz"
cache = args.dataset_root / "nofo_cache" / "roman-empire" / "graph.pt"
low_e, low_u, _, _ = torch.load(cache, map_location="cpu", weights_only=True)
low_e, low_u = low_e.numpy(), low_u.numpy()
with np.load(source) as data:
    L, graph_info = laplacian(data["edges"], low_u.shape[0])
n = L.shape[0]
shift = 2 + 1e-7
factor = splu((L - shift * sparse.eye(n)).tocsc(), permc_spec="NATURAL",
              diag_pivot_thresh=0, options={"SymmetricMode": True})
inverse = LinearOperator(L.shape, matvec=factor.solve, dtype=np.float64)
e, u = eigsh(L, k=32, ncv=100, v0=np.random.default_rng(42).standard_normal(n),
             sigma=shift, which="LM", OPinv=inverse, tol=1e-10, maxiter=20000)
order = np.argsort(e)
high_e = np.clip(e[order], 0, 2).astype(np.float32)
high_u = np.ascontiguousarray(u[:, order], dtype=np.float32)
cases = {"mixed": (np.r_[low_e[:16], high_e[-16:]], np.c_[low_u[:, :16], high_u[:, -16:]]),
         "high": (high_e, high_u)}
meta = {"solver": "eigsh shift-invert; low modes from original graph.pt", "seed": 42,
        "shift": shift, "ncv": 100, "tolerance": 1e-10, "raw_sha256": sha256(source),
        "baseline_graph_sha256": sha256(cache), "graph": graph_info}
for name, (values, basis) in cases.items():
    vectors = basis.astype(np.float64)
    residuals = np.linalg.norm(L @ vectors - values * vectors, axis=0)
    gram_error = np.linalg.norm(vectors.T @ vectors - np.eye(32), ord=2)
    if not (max(residuals) < 1e-4 and gram_error < 1e-4):
        raise ValueError(f"{name}: {max(residuals)=}, {gram_error=}")
    output = args.out / (name + ".npz")
    np.savez(output, e=values, u=np.ascontiguousarray(basis))
    meta[name] = {"e": values.tolist(), "max_residual": float(max(residuals)),
                  "gram_error": float(gram_error), "sha256": sha256(output)}
(args.out / "rank_controls.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({name: [meta[name]["e"][0], meta[name]["e"][-1], meta[name]["max_residual"]]
                  for name in cases}, indent=2))
