"""Class-space NoFo with a learned low-pass skip in its spectral response."""

import torch
from torch import nn
from torch.nn import functional as F

from ablations.models import init_linear
from .model_DTGFKAN import GrokFormer_KAN


CANDIDATES = ("lowpass", "lowpass_residual")


class PhotoLowpassNoFo(GrokFormer_KAN):
    def __init__(self, nclass, nfeat, arm, **kwargs):
        if arm not in CANDIDATES:
            raise ValueError("Unknown Photo candidate: %s" % arm)
        if kwargs.get("norm", "none") != "none":
            raise ValueError("Class-space Photo candidates require norm='none'")
        super().__init__(nclass, nfeat, **kwargs)
        self.arm = arm
        self.lowpass_gain = nn.Parameter(torch.tensor(0.25))

    def spectral_response(self, e):
        learned = self.alpha(torch.cat(self.eig_encoder(e), dim=1))
        return learned + self.lowpass_gain * (1.0 - 0.5 * e.reshape(-1, 1))

    def transformer_encoder(self, h, h_fur, layer):
        if self.arm == "lowpass":
            return super().transformer_encoder(h, h_fur, layer)
        z = self.mha_norm(h)
        mixed = self.mha_dropout(self.mha(z, z, z, layer))
        branches = torch.cat((h, mixed, h_fur), dim=-1)
        weights = self.gate_linear(self.gate_norm(branches)).softmax(dim=-1)
        fused = h + mixed * weights[:, 1:2] + h_fur * weights[:, 2:3]
        return fused + self.ffn_dropout(self.ffn(self.ffn_norm(fused)))

    def forward(self, e, u, x):
        h = self.feat_dp2(self.feat_encoder(self.feat_dp1(x)))
        response = self.spectral_response(e)
        ut = u.transpose(0, 1)
        for layer in range(self.nlayer):
            spectral = u.matmul(response * ut.matmul(h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
        return h


def build_candidate(arm, cfg, nclass, nfeat, device):
    """Initialize once and normalize the sampled spectral order readout."""
    training_fields = ("lr", "weight_decay", "epoch", "patience")
    kwargs = {key: value for key, value in cfg.items() if key not in training_fields}
    model = PhotoLowpassNoFo(nclass, nfeat, arm=arm, **kwargs).to(device)
    model.apply(init_linear)
    with torch.no_grad():
        model.alpha.weight.copy_(F.normalize(model.alpha.weight, dim=1))
    return model
