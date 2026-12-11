"""Full-graph nonharmonic filters followed by within-node spectral-token attention.

terms[:, m, :] contains T_m(L-I)[X, 1]. Project each learned response onto
these terms by Gauss-Chebyshev quadrature. A degree-M cache resolves at most
M+1 coefficients per filter, irrespective of the number of Fourier frequencies.
Attention mixes the filtered views of a paper; graph information enters these
views through the full-graph recurrence, independently of the training batch.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FourierEdges(nn.Module):
    """Learn one scalar nonharmonic expansion per filter and eigenvalue power."""

    def __init__(self, groups, k, num_freq, order):
        super().__init__()
        shape = (groups, k, num_freq)
        self.raw_gaps = nn.Parameter(torch.empty(shape).uniform_(-0.3, 0.3))
        self.offset = nn.Parameter(torch.zeros(groups, k, 1))
        self.cosine = nn.Parameter(torch.randn(shape) / math.sqrt(num_freq))
        self.sine = nn.Parameter(torch.randn(shape) / math.sqrt(num_freq))
        self.bias = nn.Parameter(torch.zeros(groups, k))
        # Start with angular bandwidth tied to the available polynomial degree.
        # The bounded frequency map and positive gaps preserve ordered banks.
        self.gap_scale = math.pi * (order + 1) / num_freq
        self.omega = 2 * math.pi * (order + 1)

    def forward(self, z):
        gaps = self.gap_scale * (0.05 + F.softplus(self.raw_gaps.float()))
        freq = self.omega * torch.tanh((self.offset.float() + gaps.cumsum(-1)) / self.omega)
        phase = z.unsqueeze(-1) * freq
        return (phase.cos() * self.cosine.float() + phase.sin() * self.sine.float()).sum(-1) + self.bias.float()


class FilterBank(nn.Module):
    def __init__(self, groups, k, num_freq, order, kan_layers, initialization="random", role_groups=None):
        super().__init__()
        q = max(128, 8 * (order + 1) * k)
        theta = (torch.arange(q, dtype=torch.float64) + 0.5) * (math.pi / q)
        t = (1 + theta.cos()) * 0.5
        powers = t[:, None, None].pow(torch.arange(1, k + 1))
        transform = (torch.arange(order + 1)[:, None] * theta).cos() * (2 / q)
        transform[0] *= 0.5
        self.register_buffer("powers", powers.float(), persistent=False)
        self.register_buffer("transform", transform.float(), persistent=False)
        self.edges = nn.ModuleList(FourierEdges(groups, k, num_freq, order) for _ in range(kan_layers))
        self.alpha = nn.Parameter(torch.full((groups, k), 1 / math.sqrt(k)))
        if initialization == "diffusion":
            self._init_diffusions(order, role_groups or (groups,))
        elif initialization != "random":
            raise ValueError("Unknown frequency-bank initialization")

    @torch.no_grad()
    def _init_diffusions(self, order, role_groups):
        # Fit the actual nonharmonic basis to a diffusion response at startup.
        # No fixed polynomial bypass is added to the learned filter.
        edge = self.edges[0]
        gaps = edge.gap_scale * (0.05 + F.softplus(edge.raw_gaps.double()))
        freq = edge.omega * torch.tanh((edge.offset.double() + gaps.cumsum(-1)) / edge.omega)
        phase = self.powers.double().unsqueeze(-1) * freq
        groups, k, nf = freq.shape
        basis = torch.cat((phase.cos(), phase.sin()), dim=-1)
        basis = (basis * self.alpha.double()[None, :, :, None]).transpose(0, 1)
        basis = basis.reshape(groups, len(self.powers), 2 * nf * k)
        ones = torch.ones_like(basis[..., :1])
        design = torch.cat((basis, ones), dim=-1)
        # For L=I-P the t in [0,1] used by the bank equals the eigenvalue of L/2.
        # Spread the groups over 1..order hops, keeping the raw token for hop zero.
        hops = torch.cat([torch.linspace(1, order, count, device=design.device) for count in role_groups]).round().long()
        adjacency_eigenvalues = 1 - 2 * self.powers[:, 0, 0].double()
        targets = adjacency_eigenvalues[None, :].pow(hops[:, None]).unsqueeze(-1)
        gram = design.transpose(1, 2) @ design
        gram.diagonal(dim1=-2, dim2=-1).add_(1.e-4 * len(self.powers))
        coefficients = torch.linalg.solve(gram, design.transpose(1, 2) @ targets).squeeze(-1)
        weights = coefficients[:, :-1].reshape(groups, k, 2 * nf)
        edge.cosine.copy_(weights[..., :nf])
        edge.sine.copy_(weights[..., nf:])
        edge.bias.copy_((coefficients[:, -1:] / self.alpha.double().sum(-1, keepdim=True)).expand_as(edge.bias))
        for extra in self.edges[1:]:
            # Stacked layers use residual updates, so zero coefficients preserve the start response.
            extra.cosine.zero_()
            extra.sine.zero_()
            extra.bias.zero_()

    def forward(self):
        z = self.edges[0](self.powers.float())
        for layer in self.edges[1:]:
            z = z + layer(0.5 * (1 + z.tanh()))
        response = (z * self.alpha.float()).sum(dim=-1)
        return (self.transform.float() @ response).T.contiguous()


class DifferentialBlock(nn.Module):
    """Pre-normalized signed softmax attention over one paper's filter tokens."""

    def __init__(self, width, heads, dropout, ff_multiplier):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 5 * width, bias=False)
        self.diff_logit = nn.Parameter(torch.zeros(heads))
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ff_multiplier * width),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_multiplier * width, width))

    def forward(self, x):
        batch, tokens, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(batch, tokens, 5, self.heads, self.head_dim)
        q1, k1, q2, k2, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scale = self.head_dim ** -0.5
        a1 = ((q1 @ k1.transpose(-1, -2)) * scale).softmax(-1)
        a2 = ((q2 @ k2.transpose(-1, -2)) * scale).softmax(-1)
        weights = a1 - self.diff_logit.sigmoid().to(a1.dtype)[None, :, None, None] * a2
        mixed = (weights @ v).transpose(1, 2).reshape(batch, tokens, width)
        x = x + self.dropout(self.out(mixed))
        return x + self.dropout(self.ffn(x))


class ScaledNoFo(nn.Module):
    def __init__(self, width, depth, groups, num_freq, order, dropout,
                 heads=4, kan_layers=1, k=4, ff_multiplier=2,
                 bank_init="random", view_norm=False, graph_roles=1, group_encoders=False, pool_views=False,
                 label_input=False, temporal_prior=False):
        super().__init__()
        if min(width, depth, groups, num_freq, order, heads, kan_layers, k, ff_multiplier) < 1:
            raise ValueError("Model dimensions and spectral order must be positive")
        if width % heads or not 0 <= dropout < 1:
            raise ValueError("Invalid head dimension or dropout")
        if graph_roles not in (1, 2, 3) or (graph_roles == 2 and groups % 2) or (graph_roles == 3 and groups % 4):
            raise ValueError("Invalid frequency-group allocation across graph roles")
        if label_input and (graph_roles == 2 or order < 2):
            raise ValueError("Leave-one-out label features require the symmetric operator and at least order two")
        self.graph_roles = graph_roles
        self.role_groups = ((groups,) if graph_roles == 1 else
                            (groups // 2, groups // 2) if graph_roles == 2 else
                            (groups // 2, groups // 4, groups // 4))
        self.order = order
        self.bank = FilterBank(groups, k, num_freq, order, kan_layers, bank_init, self.role_groups)
        self.view_norm = view_norm
        self.raw_encoder = nn.Linear(128, width)
        if group_encoders:
            # Start from identical projections. During optimization each filter
            # can specialize its own projection without increasing token width.
            shared = nn.Linear(129, width)
            self.group_weight = nn.Parameter(shared.weight.detach().T.unsqueeze(0).repeat(groups, 1, 1))
            self.group_bias = nn.Parameter(shared.bias.detach().repeat(groups, 1))
        else:
            self.spectral_encoder = nn.Linear(129, width)
        self.group_encoders = group_encoders
        self.pool_weights = None
        if pool_views:
            weights = torch.zeros(groups + 1)
            weights[0] = math.log(groups)
            self.pool_weights = nn.Parameter(weights)
        self.token_bias = nn.Parameter(torch.empty(1, groups + 1, width))
        nn.init.normal_(self.token_bias, std=0.02)
        self.blocks = nn.ModuleList(DifferentialBlock(width, heads, dropout, ff_multiplier)
                                    for _ in range(depth))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 172))
        # Initialize this optional projection after the common modules so their
        # seeded initial weights agree with the paired feature-only control.
        self.label_encoder = nn.Linear(173, width, bias=False) if label_input else None
        if temporal_prior:
            self.register_buffer("prior_bias", torch.zeros(172))
        else:
            self.prior_bias = None

    def forward(self, x, terms, label_terms=None):
        if (terms.ndim != (3 if self.graph_roles == 1 else 4) or terms.shape[-2] <= self.order
                or terms.shape[-1] != 129 or (self.graph_roles > 1 and terms.shape[1] != self.graph_roles)):
            raise ValueError("Unexpected number of graph roles, propagation terms or input channels")
        coeff = self.bank()
        terms = terms[..., :self.order + 1, :].transpose(-1, -2).to(coeff.dtype)
        if self.graph_roles == 1:
            views = F.linear(terms, coeff).transpose(1, 2)
        else:
            # Partition the existing filters between graph operators without
            # increasing the number of tokens or trainable parameters.
            weights = coeff.split(self.role_groups)
            views = torch.cat([F.linear(terms[:, i], w) for i, w in enumerate(weights)], dim=-1).transpose(1, 2)
        if self.view_norm:
            # Scale each feature view separately; retain the propagated constant
            # channel, which carries information about the degree normalization.
            features = views[..., :-1].float()
            features = features * features.square().mean(-1, keepdim=True).clamp_min(1.e-8).rsqrt()
            views = torch.cat((features.to(views.dtype), views[..., -1:]), dim=-1)
        dtype = self.raw_encoder.weight.dtype
        raw = self.raw_encoder(x.to(dtype)).unsqueeze(1)
        if self.group_encoders:
            spectral = torch.bmm(views.to(dtype).transpose(0, 1), self.group_weight).transpose(0, 1)
            spectral = spectral + self.group_bias.to(spectral.dtype)
        else:
            spectral = self.spectral_encoder(views.to(dtype))
        if self.label_encoder is not None:
            if label_terms is None or label_terms.shape != (len(x), 2, 172):
                raise ValueError("Expected two leave-one-out label propagation terms")
            # Use the same learned Fourier response on the official training-label
            # signal, truncated to two hops. The zeroth leave-one-out term is zero.
            label_coeff = coeff[:self.role_groups[0], 1:3]
            label_views = F.linear(label_terms.transpose(1, 2).to(coeff.dtype), label_coeff).transpose(1, 2).float()
            mass = label_views.abs().sum(-1, keepdim=True)
            signed_profile = label_views / mass.clamp_min(1.e-6)
            profile = torch.cat((math.sqrt(172) * signed_profile, mass.log1p()), dim=-1)
            encoded = self.label_encoder(profile.to(dtype))
            if self.graph_roles == 3:
                encoded = F.pad(encoded, (0, 0, 0, sum(self.role_groups[1:])))
            spectral = spectral + encoded
        elif label_terms is not None:
            raise ValueError("Label terms supplied to a feature-only model")
        tokens = torch.cat((raw, spectral), dim=1) + self.token_bias.to(raw.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        readout = tokens[:, 0] if self.pool_weights is None else (
            tokens * self.pool_weights.softmax(0).to(tokens.dtype)[None, :, None]).sum(1)
        logits = self.readout(readout)
        if not self.training and self.prior_bias is not None:
            logits = logits.float() + self.prior_bias
        return logits
