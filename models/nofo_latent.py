"""NoFo graph processing at a latent width independent of the class count."""

import torch
from torch import nn

from ablations.models import init_linear
from .nofo_accuracy import _node_mean_mix
from .nofo_multiscale import MultiScaleGrokFormer


WIDTHS = {"latent32": 32, "latent64": 64}
CANDIDATES = tuple(WIDTHS)


class LatentGrokFormer(MultiScaleGrokFormer):
    def __init__(self, nclass, nfeat, candidate, **kwargs):
        if candidate not in WIDTHS:
            raise ValueError("Unknown latent candidate: %s" % candidate)
        width = WIDTHS[candidate]
        # The base's class-space path already has a nonlinear input MLP and
        # equal-width graph blocks. Use it as a latent backbone; the data's
        # actual class count first enters at the two readout projections.
        kwargs["norm"] = "none"
        super().__init__(width, nfeat, arm="band_residual", **kwargs)
        self.output_norm = nn.LayerNorm(width)
        self.graph_readout = nn.Linear(width, nclass)
        self.raw_readout = nn.Linear(nfeat, nclass, bias=False)

    def transformer_encoder(self, h, h_fur, layer):
        z = self.mha_norm(h)
        mixed = self.mha_dropout(_node_mean_mix(self.mha, z, layer))
        features = torch.cat((h, mixed, h_fur), dim=-1)
        weights = self.gate_linear(self.gate_norm(features)).softmax(dim=-1)
        fused = h + weights[:, 1:2] * mixed + weights[:, 2:3] * h_fur
        return fused + self.ffn_dropout(self.ffn(self.ffn_norm(fused)))

    def forward(self, e, u, x):
        latent = super().forward(e, u, x)
        graph_logits = self.graph_readout(self.output_norm(latent))
        return graph_logits + self.raw_readout(self.feat_dp1(x))


def build_candidate(arm, cfg, nclass, nfeat, device):
    """Build a fully initialized model from a standard NoFo configuration."""
    training_fields = ("lr", "weight_decay", "epoch", "patience")
    kwargs = {key: value for key, value in cfg.items() if key not in training_fields}
    model = LatentGrokFormer(nclass, nfeat, candidate=arm, **kwargs).to(device)
    model.apply(init_linear)
    return model
