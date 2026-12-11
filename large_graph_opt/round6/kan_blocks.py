"""Paired pointwise FFN residuals and an equivalent compact spectral readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("baseline", "node_fourier", "node_gelu", "node_fourier_fixed", "spectral57")


class NodeResidual(nn.Module):
    """Augment the shared FFN at its existing normalized node input."""

    def __init__(self, ffn, variant):
        super().__init__()
        self.base = ffn
        self.fourier = variant != "node_gelu"
        self.projection = nn.Linear(ffn.layer1.in_features, 8)
        # Softplus increments yield four distinct, trainable nonharmonic scales.
        gaps = (0.5, 0.65, 0.8, 0.95)
        raw = torch.tensor([math.log(math.expm1(gap)) for gap in gaps])
        self.raw_gaps = nn.Parameter(raw, requires_grad=variant != "node_fourier_fixed")
        self.readout = nn.Linear(8 * 4 * 2, ffn.layer2.out_features, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.to(ffn.layer1.weight)

    @property
    def gelu(self):
        return self.base.gelu

    def forward(self, x):
        scales = F.softplus(self.raw_gaps).cumsum(0)
        phase = self.projection(x).unsqueeze(-1) * scales
        if self.fourier:
            first, second = phase.sin(), phase.cos() - 1
        else:
            # Two translated GELUs per projected coordinate and scale. Both
            # vanish at zero, matching the Fourier branch's origin.
            first = F.gelu(phase + 1) - 0.8413447460685429
            second = F.gelu(phase - 1) + 0.1586552539314571
        basis = torch.cat((first, second), dim=-1).flatten(1)
        return self.base(x) + self.readout(basis)


class CompactSpectrum(nn.Module):
    """One direct intercept and two effective amplitudes per (order, frequency)."""

    @torch.no_grad()
    def __init__(self, encoder, alpha):
        super().__init__()
        if (encoder.num_layers, encoder.k, encoder.num_freq) != (1, 3, 8):
            raise ValueError("spectral57 requires a single 3-order, 8-frequency bank")
        if not isinstance(alpha, nn.Linear) or alpha.in_features != 3 or alpha.out_features != 1:
            raise ValueError("spectral57 requires a scalar linear order readout")
        self.k = encoder.k
        self.num_freq = encoder.num_freq
        self.num_layers = encoder.num_layers
        self.Omega = encoder.Omega
        self.delta_min = encoder.delta_min
        deltas = encoder.freq_deltas_layers[0]
        start = F.softplus(deltas[:1]) + self.delta_min + encoder.freq_bias_layers[0]
        # Preserve the existing trainer's frequency parameter-group convention.
        self.freq_bias_layers = nn.ParameterList([nn.Parameter(start.clone())])
        self.freq_deltas_layers = nn.ParameterList([nn.Parameter(deltas[1:].clone())])
        orders = encoder.readouts_layers[0]
        weights = torch.cat([layer.weight for layer in orders], dim=0)
        biases = torch.cat([layer.bias for layer in orders], dim=0)
        mixture = alpha.weight.reshape(self.k)
        normalized = weights[:, 1:] * mixture.unsqueeze(1) / math.sqrt(self.num_freq)
        sine, cosine = normalized.split(self.num_freq, dim=1)
        self.sine = nn.Parameter(sine.contiguous())
        self.cosine = nn.Parameter(cosine.contiguous())
        intercept = ((weights[:, 0] * encoder.one_bias + biases) * mixture).sum() + cosine.sum()
        if alpha.bias is not None:
            intercept = intercept + alpha.bias[0]
        self.intercept = nn.Parameter(intercept.reshape(1))

    def _construct_freqs(self, layer_idx):
        if layer_idx != 0:
            raise IndexError(layer_idx)
        gaps = F.softplus(self.freq_deltas_layers[0]) + self.delta_min
        ordered = torch.cat((self.freq_bias_layers[0], gaps)).cumsum(0)
        return self.Omega * (ordered / self.Omega).tanh()

    def forward(self, points):
        mu = points.reshape(-1)
        powers = torch.stack([mu.pow(order) for order in range(1, self.k + 1)], dim=1)
        phase = powers.unsqueeze(-1) * self._construct_freqs(0)
        change = self.sine * phase.sin() - 2 * self.cosine * (phase * .5).sin().square()
        response = self.intercept + change.sum(dim=(1, 2))
        return [response.unsqueeze(1)]


def attach(model, variant):
    """Install on a fresh, initialized backbone before constructing the optimizer."""
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported KAN variant {variant!r}")
    if variant.startswith("node_"):
        model.ffn = NodeResidual(model.ffn, variant)
    elif variant == "spectral57":
        model.eig_encoder = CompactSpectrum(model.eig_encoder, model.alpha)
        model.alpha = nn.Identity()
    return model
