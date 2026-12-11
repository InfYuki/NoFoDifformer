"""Bounded-token graph attention for the locked round-four backbones.

The differential readout follows Ye et al. (arXiv:2410.05258) and Microsoft's
unilm/Diff-Transformer/multihead_diffattn.py. The graph adaptation uses
unordered, feature-pooled anchors as its key/value sequence. Both variants
share the same projections, tokenization, width, normalization and residual.
"""

import math

import torch
from torch import nn


VARIANTS = ("baseline", "anchor_diff", "anchor_mean", "anchor_replace")


class AnchorAttention(nn.Module):
    def __init__(self, channels, variant, anchors, width, heads, gain):
        super().__init__()
        if variant not in VARIANTS[1:]:
            raise ValueError(f"Unknown anchor variant {variant!r}")
        if anchors < 2 or heads < 1 or width < 1 or width % (2 * heads):
            raise ValueError("Use at least two anchors and a width divisible by twice the positive head count")
        if not math.isfinite(gain):
            raise ValueError("Expected a finite residual gain")
        self.variant = variant
        self.heads = heads
        self.head_dim = width // (2 * heads)
        self.gain = gain
        self.assignment = nn.Linear(channels, anchors, bias=False)
        self.query = nn.Linear(channels, width, bias=False)
        self.key = nn.Linear(channels, width, bias=False)
        self.value = nn.Linear(channels, width, bias=False)
        self.output = nn.Linear(width, channels, bias=False)
        self.lambda_vectors = nn.Parameter(torch.empty(4, self.head_dim))
        nn.init.normal_(self.lambda_vectors, std=.1)
        self.rms_weight = nn.Parameter(torch.ones(2 * self.head_dim))

    def forward(self, x, layer):
        # Nodes contribute to unlabeled anchors with learned soft assignments.
        # Pool in float32 so a popular anchor can serve >65k half-precision nodes.
        membership = self.assignment(x).softmax(-1, dtype=torch.float32)
        mass = membership.sum(0).clamp_min(1e-8)
        tokens = ((membership.T @ x.float()) / mass[:, None]).to(x.dtype)

        # bmm treats the two maps of each head as separate batches. The largest
        # score tensor is [2 * heads, N, anchors], including during backprop.
        heads, d = self.heads, self.head_dim
        queries = self.query(x).reshape(len(x), 2 * heads, d).transpose(0, 1)
        keys = self.key(tokens).reshape(len(tokens), 2 * heads, d).permute(1, 2, 0)
        scores = torch.bmm(queries * d**-.5, keys)
        maps = scores.softmax(-1, dtype=torch.float32).reshape(heads, 2, len(x), len(tokens))
        lq1, lk1, lq2, lk2 = self.lambda_vectors.float().unbind()
        initial = .8 - .6 * math.exp(-.3 * layer)
        coefficient = (lq1 * lk1).sum().exp() - (lq2 * lk2).sum().exp() + initial
        first, second = maps.unbind(1)
        if self.variant != "anchor_mean":
            weights = first - coefficient * second
        else:
            magnitude = coefficient.abs()
            weights = (first + magnitude * second) / (1. + magnitude)

        values = self.value(tokens).reshape(len(tokens), heads, 2 * d).transpose(0, 1)
        result = torch.bmm(weights.to(values.dtype), values)
        normalized = result.float() * (result.float().square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        normalized = normalized.to(result.dtype) * self.rms_weight * (1. - initial)
        return self.gain * self.output(normalized.transpose(0, 1).reshape(len(x), -1))


def _add_anchor_residual(mha, args, original):
    query, _, _, layer = args
    return original + mha.round6_anchor(query, layer)


class AnchorReplacement(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.round6_anchor = adapter
        # The training entry records this field. There is no global K^T V
        # product to drop in the replacement, and graph-block dropout is external.
        self.att_dropout = nn.Dropout(0.)

    def forward(self, query, key, value, layer):
        return self.round6_anchor(query, layer)


def attach(model, variant, *, anchors=8, width=32, heads=2, gain=None):
    """Attach once after building the backbone and before optimizer creation.

    Residuals retain the original weight keys and default to a gain of 0.1.
    The replacement discards the entire old MHA and defaults to unit gain.
    To replay, build the same backbone, attach, then load strictly. Each
    adapter shares its parameters over graph depth like the backbone MHA.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown round-six attention variant {variant!r}")
    if hasattr(model.mha, "round6_anchor"):
        raise ValueError("The attention adapter is already installed")
    if variant == "baseline":
        return model
    reference = model.linear_encoder.weight
    if gain is None:
        gain = 1. if variant == "anchor_replace" else .1
    adapter = AnchorAttention(reference.shape[0], variant, anchors, width, heads, gain)
    adapter = adapter.to(reference).train(model.mha.training)
    if variant == "anchor_replace":
        model.mha = AnchorReplacement(adapter).train(model.mha.training)
    else:
        model.mha.round6_anchor = adapter
        model.mha.register_forward_hook(_add_anchor_residual)
    return model
