"""Apply the learned nonharmonic response across the graph spectrum at the input stem."""

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import sparse
import torch
from torch import nn

from large_graph_opt.features import undirected_adjacency


VARIANTS = ("full_fixed", "full_learned")
ORDER = 12
WIDTH = 24
QUADRATURE = 64
PROJECTION_SEED = 20261210


def cache_path(dataset, root=Path("features")):
    return Path(root) / f"{dataset}-full-spectrum-m{ORDER}-d{WIDTH}.npy"


def shifted_laplacian(edges, nodes):
    """L-I = -D^(-1/2) A D^(-1/2), including zero rows for isolated nodes."""
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected an integer [edges, 2] array")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes):
        raise ValueError("Edge outside graph")
    a = undirected_adjacency(edges, nodes)
    inv = (1. / np.sqrt(np.maximum(np.diff(a.indptr), 1))).astype(np.float32)
    d = sparse.diags(inv, format="csr")
    return -(d @ a @ d).tocsr()


def terms(operator, features):
    previous = features
    current = operator @ previous
    for index in range(1, ORDER + 1):
        yield current
        if index < ORDER:
            previous, current = current, 2 * (operator @ current) - previous


def write_cache(root, dataset, out):
    # Only raw features are used from the graph cache. No labels or masks enter
    # the projection, its scale or the graph polynomial recurrence.
    source = root / "nofo_cache" / dataset / "graph.pt"
    raw = torch.load(source, map_location="cpu", weights_only=True)[2].numpy()
    edges_file = root / ("roman_empire.npz" if dataset == "roman-empire" else "arxiv_edges.npz")
    with np.load(edges_file, allow_pickle=False) as data:
        operator = shifted_laplacian(data["edges"], len(raw))
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("Expected finite, node-aligned features")
    rng = np.random.default_rng(PROJECTION_SEED)
    weights = rng.standard_normal((raw.shape[1], WIDTH)).astype(np.float32) / math.sqrt(raw.shape[1])
    projected = raw.astype(np.float32, copy=False) @ weights
    # Row normalization uses only the features of the current node.
    projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
    projected *= math.sqrt(WIDTH)
    target = cache_path(dataset, out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        bank = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32,
                                         shape=(len(raw), WIDTH, ORDER))
        for index, value in enumerate(terms(operator, projected)):
            if not np.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite graph polynomial of order {index + 1}")
            bank[:, :, index] = value
        bank.flush()
        del bank
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    checksum = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return dict(path=str(target), shape=[len(raw), WIDTH, ORDER], sha256=checksum.hexdigest(),
                projection_seed=PROJECTION_SEED)


def quadrature(reference):
    theta = (torch.arange(QUADRATURE, dtype=torch.float64) + .5) * (math.pi / QUADRATURE)
    degree = torch.arange(1, ORDER + 1, dtype=torch.float64)
    points = .5 * (1 + theta.cos())
    transform = (theta.unsqueeze(1) * degree).cos().T * (2 / QUADRATURE)
    return points.to(reference), transform.contiguous().to(reference)


def coefficients(encoder, alpha, points, transform):
    # Evaluate the existing h at lambda/2. Remove the DC component, so a
    # constant response gives exactly zero regardless of quadrature roundoff.
    response = alpha(torch.cat(encoder(points), dim=1)).reshape(-1, 1)
    return transform @ (response - response[:1])


class SpectrumStem(nn.Module):
    def __init__(self, model, variant, bank):
        super().__init__()
        self.learned = variant == "full_learned"
        weight = model.linear_encoder.weight
        points, transform = quadrature(weight)
        self.register_buffer("points", points, persistent=False)
        self.register_buffer("transform", transform, persistent=False)
        with torch.no_grad():
            initial = coefficients(model.eig_encoder, model.alpha, points, transform)
        # Give both arms the same smooth normalization. It keeps residual
        # amplitude comparable when the initial near-constant h barely varies.
        self.register_buffer("scale_floor", (.05 * initial.norm()).clamp_min(1e-8))
        self.register_buffer("fixed_coefficients", initial.detach())
        self.register_buffer("basis", bank.to(weight), persistent=False)
        self.register_buffer("fixed_features", None, persistent=False)
        self.register_load_state_dict_post_hook(clear_fixed_features)
        self.output = nn.Linear(WIDTH, weight.shape[0], bias=False).to(weight)
        nn.init.zeros_(self.output.weight)

    def forward(self, encoder, alpha):
        if not self.learned and self.fixed_features is not None:
            return self.output(self.fixed_features)
        coeff = self.fixed_coefficients
        if self.learned:
            coeff = coefficients(encoder, alpha, self.points, self.transform)
        coeff = coeff / (coeff.square().sum() + self.scale_floor.square()).sqrt()
        features = (self.basis.view(-1, ORDER) @ coeff).view(-1, WIDTH)
        if not self.learned:
            # This buffer survives epochs, and a checkpoint load invalidates it.
            # Initial evaluation can run under inference_mode before training.
            with torch.inference_mode(False):
                self.fixed_features = features.detach().clone()
            features = self.fixed_features
        return self.output(features)


def clear_fixed_features(adapter, incompatible_keys):
    adapter.fixed_features = None


def add_to_stem(adapter, encoder, alpha, module, inputs, output):
    if output.shape[0] != adapter.basis.shape[0]:
        raise ValueError("Full-spectrum cache and model inputs have different node counts")
    return output + adapter(encoder, alpha)


def attach(model, variant, path):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown full-spectrum variant {variant!r}")
    # Copy-on-write mmap safely shares CPU pages while loading multiple trials.
    bank = np.load(path, mmap_mode="c", allow_pickle=False)
    if bank.ndim != 3 or bank.shape[1:] != (WIDTH, ORDER) or bank.dtype != np.float32 or not bank.flags.c_contiguous:
        raise ValueError(f"Expected contiguous float32 [nodes, {WIDTH}, {ORDER}] at {path}")
    adapter = SpectrumStem(model, variant, torch.from_numpy(bank))
    model.full_spectrum = adapter
    model.linear_encoder.register_forward_hook(partial(add_to_stem, adapter, model.eig_encoder, model.alpha))
    return model


def verify():
    from models.model_DTGFKAN import MultiLayerParamNonHarmonicEncoding

    torch.manual_seed(59)
    rng = np.random.default_rng(13)
    edges = np.array([(0, 1), (1, 2), (1, 3), (2, 4), (4, 5), (2, 5)])
    op = shifted_laplacian(edges, 7).astype(np.float64)
    eigen, vectors = np.linalg.eigh(op.toarray())
    x = rng.normal(size=(7, WIDTH))
    bank = np.stack(list(terms(op, x)), axis=-1)
    phase = np.arccos(np.clip(eigen, -1, 1))[:, None] * np.arange(1, ORDER + 1)
    exact_basis = (vectors.T @ x)[:, :, None] * np.cos(phase)[:, None, :]
    recurrence_error = np.max(np.abs(bank - np.einsum("ni,iwj->nwj", vectors, exact_basis)))
    encoder = MultiLayerParamNonHarmonicEncoding(3, num_freq=8).double()
    alpha = nn.Linear(3, 1, bias=False).double()
    points, transform = quadrature(alpha.weight)
    coeff = coefficients(encoder, alpha, points, transform)
    approx = (torch.from_numpy(bank) @ coeff).squeeze(-1)
    # Remove the exact same quadrature mean from the dense spectral function.
    dense_h = alpha(torch.cat(encoder(torch.from_numpy((1 + eigen) / 2)), 1))
    quad_mean = alpha(torch.cat(encoder(points), 1)).mean()
    direct = torch.from_numpy(vectors) @ ((dense_h - quad_mean) * torch.from_numpy(vectors.T @ x))
    relative = (approx - direct).norm() / direct.norm()
    parameter = encoder.freq_deltas_layers[0]
    probe = torch.from_numpy(rng.normal(size=x.shape))
    analytic = torch.autograd.grad((probe * approx).sum(), parameter)[0][2].item()
    def objective():
        c = coefficients(encoder, alpha, points, transform)
        return ((torch.from_numpy(bank) @ c).squeeze(-1) * probe).sum().item()
    with torch.no_grad():
        initial = parameter[2].clone()
        parameter[2].copy_(initial + 1e-5)
        plus = objective()
        parameter[2].copy_(initial - 1e-5)
        minus = objective()
        parameter[2].copy_(initial)
    grad_error = abs(analytic - (plus - minus) / 2e-5)
    if not (recurrence_error < 1e-10 and grad_error < 1e-8 and relative.item() < .05):
        raise ArithmeticError((recurrence_error, grad_error, relative.item()))
    return dict(order=ORDER, quadrature=QUADRATURE, graph_nodes=len(x), recurrence_max_abs=recurrence_error,
                truncated_filter_relative_l2=relative.item(), frequency_gradient_abs_error=grad_error,
                frequency_gradient=analytic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=("roman-empire", "ogbn-arxiv"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("features"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and not args.dataset:
        parser.error("Supply a dataset or --verify")
    if args.verify:
        print(json.dumps(verify(), allow_nan=False), flush=True)
    if args.dataset:
        print(json.dumps(write_cache(args.root, args.dataset, args.out), allow_nan=False), flush=True)
