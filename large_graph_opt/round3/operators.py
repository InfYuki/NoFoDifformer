"""Paired candidate operators for the shared full-band hidden-space model."""

from types import MethodType

import numpy as np
import torch
from torch import nn

from large_graph_opt.features import undirected_adjacency


ARMS = (
    "baseline", "s0", "s1", "s2", "s3", "quadratic", "identity",
    "nonreturn", "return_only", "gated", "gated_const", "gated_shuffled",
    "s3_nodecay", "s3_grid",
)
SCALED = ("s2", "s3", "s3_nodecay", "s3_grid")
QUADRATIC = ("quadratic", "identity", "nonreturn", "return_only")
GATED = ("gated", "gated_const", "gated_shuffled")
STRUCTURE_WIDTH = 22
PERMUTATION_SEED = 20261210


def scale_points(points):
    """Map cached spectral endpoints to zero and one, with a finite fallback."""
    minimum, maximum = points.amin(), points.amax()
    span = maximum - minimum
    return (points - minimum) / torch.where(span > 0, span, torch.ones_like(span))


def shared_response(model, points, arm):
    if arm == "s0":
        return model.constant_response.reshape(1, 1)
    if arm in SCALED:
        points = scale_points(points)
    return model.alpha(torch.cat(model.eig_encoder(points), dim=1))


def adjacency_tensors(source, nodes, device):
    with np.load(source) as archive:
        edges = archive["edges"]
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected an integer edge list with shape [E, 2]")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes):
        raise ValueError("An edge endpoint is outside the node range")
    adjacency = undirected_adjacency(edges, nodes)
    adjacency.sort_indices()
    degree = np.diff(adjacency.indptr)
    coordinates = adjacency.tocoo()
    row, col = coordinates.row, coordinates.col
    weights = (1.0 / np.sqrt(degree[row])) * (1.0 / np.sqrt(degree[col]))
    return (
        torch.as_tensor(row, dtype=torch.long, device=device),
        torch.as_tensor(col, dtype=torch.long, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device).unsqueeze(1),
        np.bincount(row, weights=weights ** 2, minlength=nodes),
    )


def install(model, source, nodes, device, arm):
    """Install an arm before optimizer construction, leaving shared draws intact."""
    if arm not in ARMS:
        raise ValueError(f"Unknown round-three arm {arm!r}")
    if model.norm == "none":
        raise ValueError("Round-three experiments require the hidden-space model")
    row, col, value, returns = adjacency_tensors(source, nodes, device)

    def propagate(h):
        return torch.zeros_like(h).index_add(0, row, h.index_select(0, col) * value)

    if arm in {"s1", "s2", "s3_grid"}:
        for parameters in (model.eig_encoder.freq_deltas_layers, model.eig_encoder.freq_bias_layers):
            parameters.requires_grad_(False)
            if arm == "s3_grid":
                with torch.no_grad():
                    for parameter in parameters:
                        parameter.zero_()
    if arm == "s0":
        model.eig_encoder.requires_grad_(False)
        model.alpha.requires_grad_(False)
        model.constant_response = nn.Parameter(model.band_coeff.new_zeros(()))
        model.register_buffer("constant_initialized", torch.tensor(False, device=device))
    if arm in QUADRATIC:
        model.quadratic_gain = nn.Parameter(model.band_coeff.new_zeros(model.band_coeff.shape[-1]))
    if arm in {"nonreturn", "return_only"}:
        model.register_buffer("return_weight", value.new_tensor(returns).unsqueeze(1), persistent=False)
    if arm in GATED:
        model.gate_bias = nn.Parameter(model.band_coeff.new_zeros(()))
        if arm != "gated_const":
            model.gate_weight = nn.Parameter(model.band_coeff.new_zeros((STRUCTURE_WIDTH, 1)))
        if arm == "gated_shuffled":
            generator = torch.Generator(device="cpu").manual_seed(PERMUTATION_SEED)
            permutation = torch.randperm(nodes, generator=generator).to(device)
            model.register_buffer("gate_permutation", permutation, persistent=False)

    def forward(self, e, u, x):
        # Cached points are first supplied by the common training entry at forward.
        # Track initialization in the checkpoint so replay preserves the learned value.
        if arm == "s0" and not self._constant_ready:
            if not self.constant_initialized.item():
                with torch.no_grad():
                    self.constant_response.copy_(shared_response(self, e, "baseline").mean())
                    self.constant_initialized.fill_(True)
            self._constant_ready = True
        h = self.linear_encoder(self.feat_dp1(x))
        depth = self.depth_logits.softmax(0)
        output = depth[0] * h
        shared = shared_response(self, e, arm)
        if arm in GATED:
            gate = self.gate_bias
            if arm != "gated_const":
                if x.shape[1] <= STRUCTURE_WIDTH:
                    raise ValueError("Gated arms expect the last 22 input columns to contain structural features")
                features = x[:, -STRUCTURE_WIDTH:]
                if arm == "gated_shuffled":
                    features = features.index_select(0, self.gate_permutation)
                gate = gate + features @ self.gate_weight
        lo, hi = self.band_coeff.unbind()
        for layer in range(self.nlayer):
            neighbors = propagate(h)
            spectral = ((lo + hi) * h + (lo - hi) * neighbors) * .5
            if arm == "quadratic":
                spectral = spectral + self.quadratic_gain * (h - propagate(neighbors))
            elif arm == "identity":
                spectral = spectral + self.quadratic_gain * h
            elif arm == "nonreturn":
                spectral = spectral + self.quadratic_gain * (propagate(neighbors) - self.return_weight * h)
            elif arm == "return_only":
                spectral = spectral + self.quadratic_gain * self.return_weight * h
            elif arm in GATED:
                spectral = spectral + gate * (neighbors - h)
            spectral = spectral + u @ (shared * (u.T @ h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
            output = output + depth[layer + 1] * h
        return self.classify(self.feat_dp2(output))

    model._constant_ready = False
    model.forward = MethodType(forward, model)
