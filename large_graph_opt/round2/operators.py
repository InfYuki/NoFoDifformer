"""Single-change controls on the shared full-band hidden-space model."""

from types import MethodType

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from roman_diagnostics.run import install_full_band
from scripts.prepare_large_graphs import laplacian


VARIANTS = ("baseline", "affine_only", "frozen_freq", "layer_affine",
            "structure_dropout", "quadratic", "bounded_lambda", "fixed_lambda", "second_off")


def install_attention_control(module, arm):
    """Hold the original attention normalization and projections fixed across arms."""
    from models.model_DTGFKAN import lambda_init_fn

    def raw_delta(attention):
        left = (attention.lambda_q1 * attention.lambda_k1).sum().float()
        right = (attention.lambda_q2 * attention.lambda_k2).sum().float()
        return left.clamp(-30, 30).exp() - right.clamp(-30, 30).exp()

    if arm in {"bounded_lambda", "fixed_lambda"}:
        module.register_buffer("initial_delta", raw_delta(module).detach())
    if arm != "bounded_lambda":
        for name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            getattr(module, name).requires_grad_(False)

    def forward(self, q, k, v, layer, attn_bias=None):
        v = self.linear_v(v)
        kv = self.linear_k1(k).T @ v
        output = self.linear_q1(q) @ self.att_dropout(kv)
        self.lambda_init = lambda_init_fn(layer)
        if arm != "second_off":
            delta = self.initial_delta
            if arm == "bounded_lambda":
                # A smooth cap on signed movement about the original, seeded value.
                delta = delta + (raw_delta(self) - delta).tanh()
            multiplier = delta.to(q) + self.lambda_init
            other_kv = self.linear_k2(k).T @ v
            output = output - multiplier * (self.linear_q2(q) @ self.att_dropout(other_kv))
        return self.output_layer(self.layer_norm(output) * (1 - self.lambda_init))

    module.forward = MethodType(forward, module)


class StructureDropout(nn.Dropout):
    """Keep the semantic dropout and halve it for the final 22 columns."""

    def forward(self, features):
        if features.size(-1) <= 22:
            raise ValueError("Expected semantic features followed by 22 structural columns")
        semantic, structure = features.split((features.size(-1) - 22, 22), dim=-1)
        return torch.cat((super().forward(semantic),
                          F.dropout(structure, p=self.p / 2, training=self.training)), dim=-1)


def install_variant(model, edges_path, nodes, device, arm):
    """Install one experiment arm before constructing the optimizer."""
    if arm not in VARIANTS:
        raise ValueError(f"Unknown round-two arm {arm!r}")
    if model.norm == "none":
        raise ValueError("Round-two experiments require the hidden-space model")
    if arm == "frozen_freq":
        model.eig_encoder.freq_deltas_layers.requires_grad_(False)
        model.eig_encoder.freq_bias_layers.requires_grad_(False)
    if arm == "structure_dropout":
        model.feat_dp1 = StructureDropout(model.feat_dp1.p)
    if arm in {"bounded_lambda", "fixed_lambda", "second_off"}:
        install_attention_control(model.mha, arm)
    if arm not in {"layer_affine", "quadratic"}:
        install_full_band(model, edges_path, nodes, device, omit_shared=arm == "affine_only")
        return

    with np.load(edges_path) as archive:
        lap, _ = laplacian(archive["edges"], nodes)
    adj = (sp.eye(nodes, format="csr") - lap).tocoo()
    adj.eliminate_zeros()
    row, col = (torch.as_tensor(v.astype(np.int64), device=device) for v in (adj.row, adj.col))
    value = torch.as_tensor(adj.data.astype(np.float32), device=device).unsqueeze(1)

    def propagate(h):
        return torch.zeros_like(h).index_add(0, row, h.index_select(0, col) * value)

    if arm == "layer_affine":
        model.layer_band_offset = nn.Parameter(
            model.band_coeff.new_zeros((model.nlayer - 1, *model.band_coeff.shape))
        )
    else:
        model.quadratic_gain = nn.Parameter(model.band_coeff.new_zeros(model.band_coeff.shape[-1]))

    def forward(self, e, u, x):
        h = self.linear_encoder(self.feat_dp1(x))
        depth = self.depth_logits.softmax(0)
        output = depth[0] * h
        shared = self.alpha(torch.cat(self.eig_encoder(e), dim=1))
        for layer in range(self.nlayer):
            band = self.band_coeff
            if arm == "layer_affine" and layer:
                band = band + self.layer_band_offset[layer - 1]
            lo, hi = band.unbind()
            neighbors = propagate(h)
            spectral = ((lo + hi) * h + (lo - hi) * neighbors) * .5
            if arm == "quadratic":
                spectral = spectral + self.quadratic_gain * (h - propagate(neighbors))
            spectral = spectral + u @ (shared * (u.T @ h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
            output = output + depth[layer + 1] * h
        return self.classify(self.feat_dp2(output))

    model.forward = MethodType(forward, model)
