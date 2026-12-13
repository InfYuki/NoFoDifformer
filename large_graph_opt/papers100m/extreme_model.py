"""Channel-wise nonharmonic graph filters and depth-scaled differential attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from .scaled_model import DifferentialBlock, FilterBank
else:
    from scaled_model import DifferentialBlock, FilterBank


class ChannelFilterBank(FilterBank):
    @torch.no_grad()
    def _init_diffusions(self, order, role_groups):
        """Fit one group's ridge system at a time to bound startup memory per rank."""
        edge = self.edges[0]
        gaps = edge.gap_scale * (0.05 + F.softplus(edge.raw_gaps.double()))
        freq = edge.omega * torch.tanh((edge.offset.double() + gaps.cumsum(-1)) / edge.omega)
        _, k, nf = freq.shape
        powers = self.powers[:, 0].double()
        hops = torch.cat([torch.linspace(1, order, count) for count in role_groups]).round().long()
        adjacency = 1 - 2 * powers[:, 0]
        for group in range(len(hops)):
            phase = powers.unsqueeze(-1) * freq[group]
            design = torch.cat((phase.cos(), phase.sin()), dim=-1) * self.alpha[group, :, None].double()
            design = design.flatten(1)
            design = torch.cat((design, torch.ones_like(design[:, :1])), dim=1)
            gram = design.T @ design
            gram.diagonal().add_(1.e-4 * len(powers))
            rhs = design.T @ adjacency.pow(hops[group]).unsqueeze(1)
            coefficients = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).flatten()
            weights = coefficients[:-1].reshape(k, 2 * nf)
            edge.cosine[group].copy_(weights[:, :nf])
            edge.sine[group].copy_(weights[:, nf:])
            edge.bias[group].fill_(coefficients[-1] / self.alpha[group].double().sum())
        for extra in self.edges[1:]:
            extra.cosine.zero_()
            extra.sine.zero_()
            extra.bias.zero_()


class LayerScale(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.scale = nn.Parameter(torch.full((width,), (2 * depth) ** -0.5))

    def forward(self, x):
        return x * self.scale.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.gate_value = nn.Linear(width, 2 * hidden, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.down(self.dropout(F.silu(gate) * value))


class ExtremeBlock(DifferentialBlock):
    """Reuse the two signed attention maps; scale each residual independently."""

    def __init__(self, width, heads, dropout, ff_multiplier, depth):
        nn.Module.__init__(self)
        self.heads = heads
        self.head_dim = width // heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 5 * width, bias=False)
        self.diff_logit = nn.Parameter(torch.zeros(heads))
        self.out = nn.Sequential(nn.Linear(width, width, bias=False), LayerScale(width, depth))
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(width), SwiGLU(width, ff_multiplier * width, dropout),
                                 LayerScale(width, depth))


class ExtremeNoFo(nn.Module):
    def __init__(self, width, depth, groups, num_freq, order, dropout,
                 heads=4, kan_layers=1, k=4, ff_multiplier=2,
                 bank_init="random", view_norm=False, graph_roles=1, group_encoders=False,
                 pool_views=False, label_input=False, temporal_prior=False,
                 channel_blocks=8, checkpoint_blocks=False):
        super().__init__()
        if min(width, depth, groups, num_freq, order, heads, kan_layers, k, ff_multiplier, channel_blocks) < 1:
            raise ValueError("All model dimensions must be positive")
        if width % heads or 128 % channel_blocks or not 0 <= dropout < 1:
            raise ValueError("Invalid head dimension, feature-channel partition or dropout")
        if graph_roles not in (1, 2, 3) or (graph_roles == 2 and groups % 2) or (graph_roles == 3 and groups % 4):
            raise ValueError("Invalid frequency-group allocation across graph roles")
        if label_input and (graph_roles == 2 or order < 2):
            raise ValueError("Label inputs require the symmetric operator and at least order two")
        self.graph_roles = graph_roles
        self.role_groups = ((groups,) if graph_roles == 1 else
                            (groups // 2, groups // 2) if graph_roles == 2 else
                            (groups // 2, groups // 4, groups // 4))
        self.channel_blocks = channel_blocks
        self.order = order
        self.view_norm = view_norm
        self.activation_checkpointing = checkpoint_blocks
        self.raw_encoder = nn.Linear(128, width)
        device = self.raw_encoder.weight.device
        # Quadrature and diffusion initialization use double precision. Build only
        # these small modules on CPU even when constructing the dense layers on NPU.
        with torch.device("meta" if device.type == "meta" else "cpu"):
            hops = tuple(n for n in self.role_groups for _ in range(channel_blocks))
            init = "random" if device.type == "meta" and bank_init == "diffusion" else bank_init
            self.bank = ChannelFilterBank(groups * channel_blocks, k, num_freq, order, kan_layers, init, hops)
            self.label_bank = (ChannelFilterBank(self.role_groups[0], k, num_freq, 2, kan_layers, init)
                               if label_input else None)
        self.bank.to(device)
        if self.label_bank is not None:
            self.label_bank.to(device)
        self.group_encoders = group_encoders
        if group_encoders:
            projection = nn.Linear(129, width)
            self.group_weight = nn.Parameter(projection.weight.detach().T.unsqueeze(0).repeat(groups, 1, 1))
            self.group_bias = nn.Parameter(projection.bias.detach().repeat(groups, 1))
        else:
            self.spectral_encoder = nn.Linear(129, width)
        self.label_encoder = nn.Linear(173, width, bias=False) if label_input else None
        if label_input:
            self.label_gate = nn.Parameter(torch.zeros(self.role_groups[0], width))
        self.token_bias = nn.Parameter(torch.empty(1, groups + 1, width))
        nn.init.normal_(self.token_bias, std=0.02)
        self.blocks = nn.ModuleList(ExtremeBlock(width, heads, dropout, ff_multiplier, depth)
                                    for _ in range(depth))
        self.pool_weights = None
        if pool_views:
            weights = torch.zeros(groups + 1)
            weights[0] = math.log(groups)
            self.pool_weights = nn.Parameter(weights)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 172))
        self.register_buffer("prior_bias", torch.zeros(172) if temporal_prior else None)

    def _feature_views(self, terms, coeff, groups):
        # Each contiguous block of input coordinates gets its own filter per view.
        # Use the last block's response for the extra propagated constant channel.
        batch = terms.size(0)
        coeff = coeff.reshape(self.channel_blocks, groups, self.order + 1)
        terms = terms[:, :self.order + 1].to(coeff.dtype)
        features = terms[..., :128].reshape(batch, self.order + 1, self.channel_blocks, -1)
        views = features.permute(0, 2, 3, 1) @ coeff.transpose(1, 2)
        views = views.permute(0, 3, 1, 2).reshape(batch, groups, 128)
        mass = F.linear(terms[..., 128], coeff[-1]).unsqueeze(-1)
        if self.view_norm:
            views = views.float()
            views = views * views.square().mean(-1, keepdim=True).clamp_min(1.e-8).rsqrt()
        return torch.cat((views.to(mass.dtype), mass), dim=-1)

    def forward(self, x, terms, label_terms=None):
        if (terms.ndim != (3 if self.graph_roles == 1 else 4) or terms.shape[-2] <= self.order
                or terms.shape[-1] != 129 or (self.graph_roles > 1 and terms.shape[1] != self.graph_roles)):
            raise ValueError("Unexpected graph roles, propagation order or input channels")
        coeff = self.bank()
        roles = (terms,) if self.graph_roles == 1 else terms.unbind(1)
        weights = coeff.split([n * self.channel_blocks for n in self.role_groups])
        views = torch.cat([self._feature_views(t, w, n) for t, w, n in zip(roles, weights, self.role_groups)], dim=1)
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
            coeff = self.label_bank()[:, 1:3]
            labels = F.linear(label_terms.transpose(1, 2).to(coeff.dtype), coeff).transpose(1, 2).float()
            mass = labels.abs().sum(-1, keepdim=True)
            profile = torch.cat((math.sqrt(172) * labels / mass.clamp_min(1.e-6), mass.log1p()), dim=-1)
            encoded = self.label_encoder(profile.to(dtype))
            encoded = encoded * self.label_gate.sigmoid().to(encoded.dtype)
            spectral = spectral + F.pad(encoded, (0, 0, 0, sum(self.role_groups[1:])))
        elif label_terms is not None:
            raise ValueError("Label terms supplied to feature-only model")
        tokens = torch.cat((raw, spectral), dim=1) + self.token_bias.to(raw.dtype)
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        readout = tokens[:, 0] if self.pool_weights is None else (
            tokens * self.pool_weights.softmax(0).to(tokens.dtype)[None, :, None]).sum(1)
        logits = self.readout(readout)
        if not self.training and self.prior_bias is not None:
            logits = logits.float() + self.prior_bias
        return logits
