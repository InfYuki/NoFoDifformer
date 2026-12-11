"""Optional readouts for the existing shared nonharmonic frequency bank."""

from types import MethodType

import torch
from torch import nn


class GroupReadout(nn.Module):
    def __init__(self, shared, channels, groups):
        super().__init__()
        if channels % groups:
            raise ValueError("Hidden width must be divisible by group count")
        self.shared = shared
        self.offset = nn.Parameter(shared.weight.new_zeros(shared.in_features, groups))
        self.channels_per_group = channels // groups

    def forward(self, bank):
        offsets = self.offset - self.offset.mean(dim=1, keepdim=True)
        response = self.shared(bank) + bank @ offsets
        return response.repeat_interleave(self.channels_per_group, dim=1)


def install(net, variant):
    if variant == "group4":
        net.alpha = GroupReadout(net.alpha, net.band_coeff.shape[1], groups=4)
    elif variant == "local_readout":
        net.input_residual = nn.Linear(net.linear_encoder.in_features, net.classify.out_features,
                                      bias=False).to(net.band_coeff)
        nn.init.zeros_(net.input_residual.weight)
        graph_forward = net.forward

        def forward(self, eigenvalues, basis, x):
            return graph_forward(eigenvalues, basis, x) + self.input_residual(x)

        net.forward = MethodType(forward, net)
    elif variant != "none":
        raise ValueError(f"Unsupported variant {variant}")
