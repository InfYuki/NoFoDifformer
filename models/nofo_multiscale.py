"""NoFo candidates with channel-specific graph filters and a zero-hop readout."""

import torch
from torch import nn

from ablations.models import init_linear
from .model_DTGFKAN import GrokFormer_KAN


CANDIDATES = ("channel_bank", "band_residual")


class MultiScaleGrokFormer(GrokFormer_KAN):
    def __init__(self, nclass, nfeat, arm, **kwargs):
        if arm not in CANDIDATES:
            raise ValueError("Unknown multiscale candidate: %s" % arm)
        super().__init__(nclass, nfeat, **kwargs)
        self.arm = arm
        channels = nclass if self.norm == "none" else self.hidden_dim
        if self.norm != "none":
            self.linear_encoder = nn.Linear(nfeat, channels)

        # Each output channel chooses its own mixture of the unpropagated
        # features and the states after every graph block.
        logits = torch.zeros(self.nlayer + 1, channels)
        logits[0].fill_(1.0)
        self.depth_logits = nn.Parameter(logits)
        if arm == "channel_bank":
            # Start from the original scalar response, then allow each channel
            # to specialize the coefficients of its learned spectral orders.
            self.channel_delta = nn.Parameter(torch.zeros(self.k, channels))
        else:
            # For normalized Laplacian eigenvalues mu in [0, 2], this starts
            # at 0.5 * (1 - mu). Both coefficients remain signed and trainable.
            coeff = torch.empty(2, channels)
            coeff[0].fill_(0.5)
            coeff[1].fill_(-0.5)
            self.band_coeff = nn.Parameter(coeff)

    def spectral_response(self, eigenvalues):
        bank = torch.cat(self.eig_encoder(eigenvalues), dim=1)
        shared = self.alpha(bank)
        if self.arm == "channel_bank":
            return shared + bank.matmul(self.channel_delta)
        high = (0.5 * eigenvalues.reshape(-1, 1)).clamp(0.0, 1.0)
        bands = torch.cat((1.0 - high, high), dim=1)
        return shared + bands.matmul(self.band_coeff)

    def forward(self, e, u, x):
        h = self.feat_dp1(x)
        if self.norm == "none":
            h = self.feat_dp2(self.feat_encoder(h))
        else:
            h = self.linear_encoder(h)
        response = self.spectral_response(e)
        weights = self.depth_logits.softmax(dim=0)
        output = weights[0] * h
        ut = u.transpose(0, 1)
        for layer in range(self.nlayer):
            spectral = u.matmul(response * ut.matmul(h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
            output = output + weights[layer + 1] * h
        if self.norm == "none":
            return output
        return self.classify(self.feat_dp2(output))


def build_candidate(arm, cfg, nclass, nfeat, device):
    """Build from a NoFo training configuration and apply its linear initializer."""
    training_fields = ("lr", "weight_decay", "epoch", "patience")
    kwargs = {key: value for key, value in cfg.items() if key not in training_fields}
    model = MultiScaleGrokFormer(nclass, nfeat, arm=arm, **kwargs).to(device)
    model.apply(init_linear)
    return model
