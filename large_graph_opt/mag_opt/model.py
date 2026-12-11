"""Mini-batch MAG classifiers over precomputed paper metapaths and graph polynomials.

Each row of the polynomial bank must be [T_m(L-I) X_proj] for m=0,...,M,
where L is the full symmetric normalized citation Laplacian. Batching selects
paper rows only after graph propagation. Column zero of the relation bank is
the unpropagated paper input. Its other columns are ordered relation features.
"""

import math

import torch
from torch import nn

from models.model_DTGFKAN import MultiLayerParamNonHarmonicEncoding


FAMILIES = ("mlp_x", "mlp_rel", "concat", "gated", "diff")
SPECTRA = ("none", "fixed", "learned")


class GraphSpectrum(nn.Module):
    """Project the archived nonharmonic response onto the full graph Chebyshev basis."""

    def __init__(self, order, width, hidden, k, num_freq, scales, half_lambda, fixed):
        super().__init__()
        if min(order, width, k, num_freq, scales) < 1:
            raise ValueError("Positive graph polynomial order, width, K, Nf and scale count required")
        # First-kind Gauss-Chebyshev nodes in x=lambda-1. T_m(x)=cos(m*theta).
        samples = max(64, 4 * (order + 1), 4 * k * num_freq)
        theta = (torch.arange(samples, dtype=torch.float64) + .5) * (math.pi / samples)
        lambdas = 1 + theta.cos()
        dilations = torch.pow(.5, torch.arange(scales, dtype=torch.float64))
        points = dilations[:, None] * lambdas / (2 if half_lambda else 1)
        degrees = torch.arange(order + 1, dtype=torch.float64)
        transform = (theta[:, None] * degrees).cos() * (2 / samples)
        transform[:, 0] *= .5
        self.register_buffer("points", points.float())
        self.register_buffer("transform", transform.float())
        self.order = order
        self.width = width
        self.scales = scales
        self.eig_encoder = MultiLayerParamNonHarmonicEncoding(k=k, num_freq=num_freq)
        self.alpha = nn.Linear(k, scales, bias=False)
        self.output = nn.Sequential(nn.Linear(scales * width, hidden, bias=False), nn.LayerNorm(hidden))
        # This parameter also belongs to the frozen-response arm. In both arms
        # the decoder and residual gain learn to use the same initial graph signal.
        self.gain = nn.Parameter(torch.full((hidden,), .2))
        self.register_buffer("fixed_coefficients", None)
        if fixed:
            with torch.no_grad():
                self.fixed_coefficients = self.response_coefficients().detach()
            self.eig_encoder.requires_grad_(False)
            self.alpha.requires_grad_(False)

    def response_coefficients(self):
        basis_functions = torch.cat(self.eig_encoder(self.points.flatten()), dim=1)
        basis_functions = basis_functions.reshape(self.scales, self.points.shape[1], -1)
        # h_s(lambda) = alpha_s dot encoder(2**(-s) * lambda [/2]).
        response = (basis_functions * self.alpha.weight[:, None, :]).sum(dim=-1)
        return response @ self.transform

    def coefficients(self):
        if self.fixed_coefficients is not None:
            return self.fixed_coefficients
        return self.response_coefficients()

    def forward(self, cheb):
        if cheb is None or cheb.ndim != 3 or cheb.shape[1:] != (self.order + 1, self.width):
            raise ValueError(f"Expected Chebyshev bank [batch, {self.order + 1}, {self.width}]")
        coeff = self.coefficients()
        filtered = torch.matmul(coeff, cheb.to(dtype=coeff.dtype))
        return self.gain * self.output(filtered.flatten(1))


class RelationProjection(nn.Module):
    """Independent D-to-H projection for every ordered relation, batched over relations."""

    def __init__(self, relations, inputs, hidden):
        super().__init__()
        bound = inputs ** -.5
        self.weight = nn.Parameter(torch.empty(relations, inputs, hidden).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(relations, hidden))
        self.normalize = nn.LayerNorm(hidden)
        self.activate = nn.GELU()

    def forward(self, relations):
        projected = torch.bmm(relations.transpose(0, 1), self.weight).transpose(0, 1)
        return self.activate(self.normalize(projected + self.bias))


class DifferentialPool(nn.Module):
    """Paper queries attend over the relation axis with a learned difference of two distributions."""

    def __init__(self, hidden, heads):
        super().__init__()
        if heads < 1 or hidden % heads:
            raise ValueError("Differential pooling requires hidden divisible by positive heads")
        self.heads = heads
        self.head_dim = hidden // heads
        self.query = nn.Linear(hidden, 2 * hidden, bias=False)
        self.key = nn.Linear(hidden, 2 * hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.subtract_logits = nn.Parameter(torch.zeros(heads))
        self.output = nn.Linear(hidden, hidden, bias=False)

    def forward(self, tokens):
        batch, relations, hidden = tokens.shape
        q = self.query(tokens[:, 0]).reshape(batch, 1, 2, self.heads, self.head_dim)
        k = self.key(tokens).reshape(batch, relations, 2, self.heads, self.head_dim)
        scores = (q * k).sum(dim=-1) * (self.head_dim ** -.5)
        first, second = scores.softmax(dim=1).unbind(dim=2)
        weights = first - self.subtract_logits.sigmoid() * second
        values = self.value(tokens).reshape(batch, relations, self.heads, self.head_dim)
        pooled = (weights.unsqueeze(-1) * values).sum(dim=1)
        return self.output(pooled.reshape(batch, hidden))


class MagModel(nn.Module):
    """Two MLP controls and three relation fusion models with optional graph spectrum.

    mlp_x uses a raw-paper MLP. mlp_rel flattens the raw relation features into
    the MLP. concat, gated and diff share separate nonlinear token encoders
    and a dense concatenation readout. gated and diff add a per-paper relation
    pooling residual. Holding the family fixed, choose spectrum='none',
    'fixed' or 'learned' to ablate the graph branch or its frequency learning.
    spectral_scales controls the number of jointly learned dilated responses.
    """

    def __init__(self, num_relations, in_dim, num_classes, *, family="diff",
                 spectrum="learned", cheb_order=8, cheb_dim=32, hidden=128,
                 depth=2, heads=4, dropout=.4, input_dropout=.1, k=3,
                 num_freq=8, spectral_scales=1, half_lambda=True):
        super().__init__()
        if family not in FAMILIES or spectrum not in SPECTRA:
            raise ValueError(f"Unknown model family/spectrum {family!r}/{spectrum!r}")
        if min(num_relations, in_dim, num_classes, hidden) < 1 or depth < 0:
            raise ValueError("Invalid feature, relation, hidden, class or depth dimension")
        if family in ("mlp_x", "mlp_rel") and spectrum != "none":
            raise ValueError("Use spectrum='none' for MLP controls")
        self.family = family
        self.num_relations = num_relations
        self.in_dim = in_dim
        self.input_dropout = nn.Dropout(input_dropout)
        self.dropout = nn.Dropout(dropout)
        self.raw = nn.Linear(in_dim, hidden)
        self.project = None
        self.combine = None
        self.pool = None
        if family == "mlp_rel":
            self.combine = nn.Linear(num_relations * in_dim, hidden)
        elif family != "mlp_x":
            self.project = RelationProjection(num_relations, in_dim, hidden)
            self.combine = nn.Linear(num_relations * hidden, hidden)
            if family == "gated":
                self.pool = nn.Sequential(nn.Linear(hidden, hidden // 2 or 1), nn.Tanh(),
                                          nn.Linear(hidden // 2 or 1, 1))
            elif family == "diff":
                self.pool = DifferentialPool(hidden, heads)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.Dropout(dropout))
            for _ in range(depth)
        ])
        self.classifier = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(hidden, num_classes))
        self.raw_classifier = nn.Linear(in_dim, num_classes, bias=False)
        # Instantiate the optional branch last so identical seeds give all graph
        # ablations identical initialization of their shared relation backbone.
        self.spectral = None
        if spectrum != "none":
            self.spectral = GraphSpectrum(cheb_order, cheb_dim, hidden, k, num_freq, spectral_scales,
                                          half_lambda, fixed=spectrum == "fixed")

    def spectral_coefficients(self):
        """Return [scales, order+1] Chebyshev coefficients or None for non-spectral models."""
        return self.spectral.coefficients() if self.spectral is not None else None

    def forward(self, relations, cheb=None):
        if relations.ndim != 3 or relations.shape[1:] != (self.num_relations, self.in_dim):
            raise ValueError(f"Expected relation features [batch, {self.num_relations}, {self.in_dim}]")
        relations = self.input_dropout(relations.to(dtype=self.raw.weight.dtype))
        raw = relations[:, 0]
        hidden = self.raw(raw)
        if self.family == "mlp_rel":
            hidden = hidden + self.combine(relations.flatten(1))
        elif self.project is not None:
            tokens = self.project(relations)
            fused = self.combine(tokens.flatten(1))
            if self.family == "gated":
                fused = fused + (tokens * self.pool(tokens).softmax(dim=1)).sum(dim=1)
            elif self.family == "diff":
                fused = fused + self.pool(tokens)
            hidden = hidden + self.dropout(fused)
        if self.spectral is not None:
            if cheb is None or cheb.shape[0] != raw.shape[0]:
                raise ValueError("One Chebyshev feature row is required per paper")
            hidden = hidden + self.spectral(cheb)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.classifier(hidden) + self.raw_classifier(raw)
