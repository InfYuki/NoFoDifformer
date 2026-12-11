"""Full-band NoFo blocks with configurable permutation-equivariant local information."""
from types import MethodType

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def topology_features(adjacency):
    """Degree histogram diffusion. Uses only the binary undirected input graph."""
    adj = sp.csr_matrix(adjacency, dtype=np.float32, copy=True)
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj = adj.maximum(adj.T).tocsr()
    adj.data.fill(1)
    degree = np.diff(adj.indptr)
    bins = np.searchsorted([1, 2, 3, 4, 5, 7, 10, 16, 32, 64], degree, side="left")
    hist = np.concatenate([np.eye(11, dtype=np.float32)[bins],
                           np.log1p(degree).astype(np.float32)[:, None]], axis=1)
    inv_degree = (1 / np.maximum(degree, 1)).astype(np.float32)[:, None]
    blocks = [hist]
    for _ in range(3):
        hist = (adj @ hist) * inv_degree
        blocks.append(hist)
    value = np.concatenate(blocks, axis=1)
    # Full-graph standardization of structure alone in a transductive task.
    value = (value - value.mean(axis=0)) / value.std(axis=0).clip(min=.02)
    return torch.from_numpy(value)


def install_local_path(model, propagate, mode="local", structure=None):
    """Attach to a band_residual model with hidden-space propagation, before optimizer setup."""
    if mode not in {"baseline", "local", "structure", "both", "structure_gated"} or model.norm == "none":
        raise ValueError("Expected a hidden-space model and a supported local operator mode")
    ref = model.linear_encoder.weight
    width = ref.size(0)
    if mode in {"structure", "both", "structure_gated"}:
        if structure is None:
            raise ValueError("Structure mode requires topology features")
        model.register_buffer("graph_structure", structure.to(ref), persistent=False)
        model.structure_encoder = nn.Linear(structure.size(1), width, bias=False).to(ref)
        if mode == "structure_gated":
            model.structure_gain = nn.Parameter(ref.new_zeros(width))
    if mode in {"local", "both"}:
        model.center_transforms = nn.ModuleList(nn.Linear(width, width) for _ in range(model.nlayer)).to(ref)
        model.neighbor_transforms = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(model.nlayer)).to(ref)
        model.local_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(model.nlayer)).to(ref)
        model.local_gain = nn.Parameter(ref.new_full((model.nlayer, width), .3))

    def forward(self, e, u, x):
        h = self.linear_encoder(self.feat_dp1(x))
        if hasattr(self, "structure_encoder"):
            embedding = self.structure_encoder(self.graph_structure)
            if hasattr(self, "structure_gain"):
                embedding = embedding * self.structure_gain
            h = h + embedding
        depth = self.depth_logits.softmax(dim=0)
        out = depth[0] * h
        response = self.alpha(torch.cat(self.eig_encoder(e), dim=1))
        lo, hi = self.band_coeff.unbind()
        for layer in range(self.nlayer):
            neighbors = propagate(h)
            filtered = .5 * ((lo + hi) * h + (lo - hi) * neighbors)
            filtered = filtered + u @ (response * (u.T @ h))
            updated = self.transformer_encoder(h, self.prop_dropout(filtered), layer)
            if hasattr(self, "center_transforms"):
                message = self.center_transforms[layer](h) + self.neighbor_transforms[layer](neighbors)
                message = torch.nn.functional.gelu(self.local_norms[layer](message))
                updated = updated + self.local_gain[layer] * self.ffn_dropout(message)
            h = updated
            out = out + depth[layer + 1] * h
        return self.classify(self.feat_dp2(out))
    model.forward = MethodType(forward, model)
    return model
