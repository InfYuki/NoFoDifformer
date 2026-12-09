"""Parallel feature and spectral classifiers for sparse Actor node attributes."""

import math

import torch
from torch import nn

from ablations.models import init_linear
from .model_DTGFKAN import (Diff_MultiHeadAttention_Optimized, FeedForwardNetwork,
                            MultiLayerParamNonHarmonicEncoding)
from .nofo_accuracy import _node_mean_mix


WIDTHS = {"parallel32": 32, "parallel64": 64}
CANDIDATES = tuple(WIDTHS)


class ActorParallelNoFo(nn.Module):
    def __init__(self, arm, cfg, nclass, nfeat):
        super().__init__()
        if arm not in WIDTHS:
            raise ValueError("Unknown parallel candidate: %s" % arm)
        width = WIDTHS[arm]
        self.nlayer = cfg.get("nlayer", 1)
        if self.nlayer < 1:
            raise ValueError("Expected at least one spectral propagation layer")
        use_attention = cfg.get("use_attention", True)
        if not isinstance(use_attention, bool):
            raise ValueError("use_attention must be Boolean")
        hidden = cfg.get("hidden_dim", 128)
        self.feature_dropout = nn.Dropout(cfg.get("feat_dropout", 0.0))
        self.prop_dropout = nn.Dropout(cfg.get("prop_dropout", 0.0))
        self.update_dropout = nn.Dropout(cfg.get("tran_dropout", 0.0))

        self.raw_stem = nn.Sequential(nn.Linear(nfeat, hidden), nn.LayerNorm(hidden),
                                      nn.GELU(), self.feature_dropout, nn.Linear(hidden, width))
        self.raw_pre_norm = nn.LayerNorm(width)
        self.raw_mlp = FeedForwardNetwork(width, hidden, width)
        self.raw_norm = nn.LayerNorm(width)

        self.graph_stem = nn.Linear(nfeat, width)
        k = cfg.get("k", 10)
        self.eig_encoder = MultiLayerParamNonHarmonicEncoding(
            k, hidden_dim=cfg.get("dim", 32), num_freq=cfg.get("num_freq"),
            Omega=cfg.get("Omega", 50.0), delta_min=cfg.get("delta_min", 0.25),
            weight_penalty=cfg.get("weight_penalty", 1e-4),
            num_layers=cfg.get("num_layers", 1), residual=cfg.get("residual", True))
        self.alpha = nn.Linear(k, 1, bias=False)
        # Initially half the channels carry low-pass features, the others
        # high-pass features. Signed coefficients can move across both bands.
        coefficients = torch.zeros(2, width)
        coefficients[0, :width // 2] = 1.0
        coefficients[1, width // 2:] = 1.0
        self.band_coeff = nn.Parameter(coefficients)
        self.graph_norm = nn.LayerNorm(width)
        self.attention = (Diff_MultiHeadAttention_Optimized(
            width, cfg.get("nheads", 1), self.update_dropout.p) if use_attention else None)
        self.gate = nn.Linear(2 * width, 2)
        self.readout = nn.Linear(width, nclass)

    def spectral_response(self, eigenvalues):
        learned = self.alpha(torch.cat(self.eig_encoder(eigenvalues), dim=1))
        high = (0.5 * eigenvalues.reshape(-1, 1)).clamp(0.0, 1.0)
        return learned + torch.cat((1.0 - high, high), dim=1).matmul(self.band_coeff)

    def forward(self, e, u, x):
        x = self.feature_dropout(x)
        raw = self.raw_stem(x)
        raw = self.raw_norm(raw + self.update_dropout(self.raw_mlp(self.raw_pre_norm(raw))))

        graph = self.graph_stem(x)
        response = self.spectral_response(e)
        ut = u.transpose(0, 1)
        for layer in range(self.nlayer):
            graph = self.graph_norm(self.prop_dropout(u.matmul(response * ut.matmul(graph))))
            if self.attention is not None:
                mixed = _node_mean_mix(self.attention, graph, layer)
                graph = self.graph_norm(graph + self.update_dropout(mixed))
        weights = self.gate(torch.cat((raw, graph), dim=-1)).softmax(dim=-1)
        return self.readout(weights[:, :1] * raw + weights[:, 1:] * graph)


def build_candidate(arm, cfg, nclass, nfeat, device):
    """Initialize one Actor candidate using a standard NoFo training config."""
    model = ActorParallelNoFo(arm, cfg, nclass, nfeat).to(device)
    model.apply(init_linear)
    with torch.no_grad():
        # Start with a 3:1 raw-feature prior when input-dependent logits are zero.
        model.gate.bias[0] = math.log(3.0)
    return model
