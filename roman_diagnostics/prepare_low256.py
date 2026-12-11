"""Generate low256.npz using the same normalized Laplacian and solver as low32."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, required=True)
parser.add_argument("--dataset-root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.project))
from scripts.prepare_large_graphs import laplacian, spectrum, sha256

datafile = args.dataset_root / "roman_empire.npz"
with np.load(datafile) as raw:
    features = raw["node_features"].astype(np.float64)
    L, graph = laplacian(raw["edges"], len(features))

settings = SimpleNamespace(rank=256, ncv=513, dataset="roman-empire", threads=1,
                           tol=1e-6, maxiter=20000, workspace_mib=1024,
                           residual_tol=1e-4, seed=42)
e, u, metadata = spectrum(L, settings)
output = args.out / "low256.npz"
np.savez(output, e=e, u=u)
features -= features.mean(axis=0)
projections = u.astype(np.float64).T @ features
metadata.update({"graph": graph, "source_sha256": sha256(datafile), "output_sha256": sha256(output),
                 "centered_feature_energy_fraction": float((projections**2).sum() / (features**2).sum())})
(args.out / "low256.json").write_text(json.dumps(metadata, indent=2))
print(e[[0, -1]], metadata["max_residual"], metadata["orthogonality_error_2norm"], metadata["centered_feature_energy_fraction"])
