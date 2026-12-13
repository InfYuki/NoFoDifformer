"""Factorial ablations of token mixing and graph filtering in ExtremeNoFo."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from .extreme_model import ChannelFilterBank, ExtremeNoFo
else:
    from extreme_model import ChannelFilterBank, ExtremeNoFo


class RMSNorm(nn.Module):
    """Reduce in FP32 even under BF16 autocast. Scale along the last axis."""

    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*shape))

    def forward(self, x):
        y = x.float()
        y = y * (y.square().mean(dim=-1, keepdim=True) + 1.e-6).rsqrt()
        return (y * self.weight).to(x.dtype)


class NormalizeQK(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.norm = RMSNorm(4, heads, head_dim)
        self.heads, self.head_dim = heads, head_dim

    def forward(self, qkv):
        # The original differential block packs Q1,K1,Q2,K2,V in that order.
        packed = qkv.reshape(*qkv.shape[:-1], 5, self.heads, self.head_dim)
        qk = self.norm(packed[..., :4, :, :])
        return torch.cat((qk, packed[..., 4:, :, :]), dim=-3).reshape_as(qkv)


class SharedRoutedSwiGLU(nn.Module):
    """One shared and up to four softly routed experts in the original FFN.

    Each expert owns disjoint hidden rows of gate/value and the corresponding
    columns of down. Scaling before down sums all experts in one dense GEMM.
    Uniform routing reproduces the original SwiGLU, including its output scale.
    """

    def __init__(self, ffn):
        super().__init__()
        self.gate_value, self.dropout, self.down = ffn.gate_value, ffn.dropout, ffn.down
        hidden = self.down.in_features
        self.experts = min(4, hidden - 1)
        self.expert_width = max(1, hidden // (2 * self.experts))
        self.shared = hidden - self.expert_width * self.experts
        self.router = nn.Linear(self.down.out_features, self.experts, bias=False)
        nn.init.zeros_(self.router.weight)

    def forward(self, x):
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        hidden = self.dropout(F.silu(gate) * value)
        route = self.router(x).float().softmax(-1) * self.experts
        routed = hidden[..., self.shared:].unflatten(-1, (self.experts, self.expert_width))
        routed = routed * route.to(hidden.dtype).unsqueeze(-1)
        return self.down(torch.cat((hidden[..., :self.shared], routed.flatten(-2)), dim=-1))


class ResolutionBank(ChannelFilterBank):
    """Match the frequency scale to the order of the cached Chebyshev terms."""

    def __init__(self, groups, k, num_freq, order, kan_layers, initialization, role_groups):
        super().__init__(groups, k, num_freq, order, kan_layers, "random")
        # t=(1+cos(theta))/2. For phase w*t^j the peak angular speed is
        # |w|*max_t j*t^(j-1/2)*sqrt(1-t), attained at t=1-1/(2j).
        # Leave a guard band for the nonzero Chebyshev tails. The final
        # projection, not this local speed bound, enforces the hard degree cap.
        j = torch.arange(1, k + 1, dtype=torch.float32).reshape(1, k, 1)
        peak = (j * .5).sqrt() * (1 - .5 / j).pow(j - .5)
        for i, edge in enumerate(self.edges):
            # Only the first edge sees t^j. Later residual edges see a bounded
            # nonlinear activation, so use the same conservative limit for all.
            limit = .8 * order / (peak if i == 0 else peak.amax())
            del edge.omega, edge.gap_scale
            edge.register_buffer("omega", limit, persistent=False)
            edge.register_buffer("gap_scale", 2 * limit / num_freq, persistent=False)
        if initialization == "diffusion" and not self.powers.is_meta:
            self._init_diffusions(order, role_groups)

    @torch.no_grad()
    def _init_diffusions(self, order, role_groups):
        # Fit a continuum of lazy walks P[(1-u)I+uP]^(order-1). The raw token
        # already carries hop zero. Each role and channel gets the same grid
        # of scales and independent nonharmonic parameters, with no bypass.
        edge = self.edges[0]
        gaps = edge.gap_scale.double() * (.05 + F.softplus(edge.raw_gaps.double()))
        limit = edge.omega.double()
        freq = limit * ((edge.offset.double() + gaps.cumsum(-1)) / limit).tanh()
        powers = self.powers[:, 0].double()
        p = 1 - 2 * powers[:, 0]
        scales = [(g + .5) / n for n in role_groups for g in range(n)]
        for group, u in enumerate(scales):
            target = p * (1 - u + u * p).pow(order - 1)
            phase = powers.unsqueeze(-1) * freq[group]
            alpha = self.alpha[group].double()
            basis = torch.cat((phase.cos(), phase.sin()), dim=-1) * alpha[:, None]
            design = torch.cat((basis.flatten(1), torch.ones_like(p[:, None])), dim=1)
            gram = design.T @ design
            gram.diagonal().add_(1.e-6 * len(p))
            rhs = design.T @ target[:, None]
            fitted = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).flatten()
            cosine, sine = fitted[:-1].reshape(len(alpha), -1).chunk(2, dim=-1)
            edge.cosine[group].copy_(cosine)
            edge.sine[group].copy_(sine)
            edge.bias[group].fill_(fitted[-1] / alpha.sum())
        for extra in self.edges[1:]:
            extra.cosine.zero_()
            extra.sine.zero_()
            extra.bias.zero_()

    def forward(self):
        with torch.autocast(self.powers.device.type, enabled=False):
            return super().forward()


def label_profile(label_terms, coeff):
    """Encode each leave-one-out hop before mixing so amplitudes stay trainable."""
    with torch.autocast(label_terms.device.type, enabled=False):
        # T1=-P and T2=2P^2-I. The excluded source makes the identity term zero.
        direct, second = label_terms.float().unbind(1)
        hops = torch.stack((-direct, .5 * second), dim=1)
        weights = torch.stack((-coeff[:, 1], 2 * coeff[:, 2]), dim=1).float()
        mass = hops.abs().sum(-1)
        # The denominator is independent of learned weights. Shrink vanishing
        # evidence smoothly and keep uncertainty even if signed classes cancel.
        profiles = hops / (mass.unsqueeze(-1) + 1.e-3)
        classes = F.linear(profiles.transpose(1, 2), weights).transpose(1, 2)
        strength = F.linear(mass.log1p(), weights.abs()).unsqueeze(-1)
        return torch.cat((math.sqrt(172) * classes, strength), dim=-1)


class FrontierNoFo(ExtremeNoFo):
    def __init__(self, width, depth, groups, num_freq, order, dropout,
                 heads=4, kan_layers=1, k=4, ff_multiplier=2,
                 bank_init="random", view_norm=False, graph_roles=1, group_encoders=False,
                 pool_views=False, label_input=False, temporal_prior=False,
                 channel_blocks=8, checkpoint_blocks=False, *, recipe="base"):
        if recipe not in ("base", "llm", "spectral", "joint"):
            raise ValueError("Unknown FrontierNoFo recipe")
        if bank_init not in ("random", "diffusion"):
            raise ValueError("Unknown frequency-bank initialization")
        spectral = recipe in ("spectral", "joint")
        super().__init__(width, depth, groups, num_freq, order, dropout, heads, kan_layers,
                         k, ff_multiplier, "random" if spectral else bank_init, view_norm,
                         graph_roles, group_encoders, pool_views, label_input, temporal_prior,
                         channel_blocks, checkpoint_blocks)
        self.recipe = recipe
        if spectral:
            # Allocate one separate response for the propagated constant, which
            # otherwise shares the filter of the last 128/channel_blocks features.
            device = self.raw_encoder.weight.device
            with torch.device("meta" if device.type == "meta" else "cpu"):
                layout = tuple(n for n in self.role_groups for _ in range(channel_blocks + 1))
                self.bank = ResolutionBank(sum(layout), k, num_freq, order, kan_layers, bank_init, layout)
                if label_input:
                    n = self.role_groups[0]
                    self.label_bank = ResolutionBank(n, k, num_freq, 2, kan_layers, bank_init, (n,))
            self.bank.to(device)
            if label_input:
                self.label_bank.to(device)
        if recipe in ("llm", "joint"):
            for block in self.blocks:
                block.attn_norm = RMSNorm(width)
                block.qkv = nn.Sequential(block.qkv, NormalizeQK(heads, width // heads))
                block.ffn[0] = RMSNorm(width)
                if width * ff_multiplier >= 3:
                    block.ffn[1] = SharedRoutedSwiGLU(block.ffn[1])
            self.readout[0] = RMSNorm(width)

    def _spectral_views(self, terms, coeff, groups):
        batch = terms.size(0)
        coeff = coeff.reshape(self.channel_blocks + 1, groups, self.order + 1)
        terms = terms[:, :self.order + 1].to(coeff.dtype)
        features = terms[..., :128].reshape(batch, self.order + 1, self.channel_blocks, -1)
        views = features.permute(0, 2, 3, 1) @ coeff[:-1].transpose(1, 2)
        views = views.permute(0, 3, 1, 2).reshape(batch, groups, 128)
        mass = F.linear(terms[..., 128], coeff[-1]).unsqueeze(-1)
        if self.view_norm:
            views = views.float()
            views = views * views.square().mean(-1, keepdim=True).clamp_min(1.e-8).rsqrt()
        return torch.cat((views.to(mass.dtype), mass), dim=-1)

    def forward(self, x, terms, label_terms=None):
        if self.recipe in ("base", "llm"):
            return super().forward(x, terms, label_terms)
        if (terms.ndim != (3 if self.graph_roles == 1 else 4) or terms.shape[-2] <= self.order
                or terms.shape[-1] != 129 or (self.graph_roles > 1 and terms.shape[1] != self.graph_roles)):
            raise ValueError("Unexpected graph roles, propagation order or input channels")
        roles = (terms,) if self.graph_roles == 1 else terms.unbind(1)
        weights = self.bank().split([n * (self.channel_blocks + 1) for n in self.role_groups])
        views = torch.cat([self._spectral_views(t, w, n)
                           for t, w, n in zip(roles, weights, self.role_groups)], dim=1)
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
            encoded = self.label_encoder(label_profile(label_terms, self.label_bank()).to(dtype))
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
