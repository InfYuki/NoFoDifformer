"""Accuracy candidates using the original NoFo parameterization and input format."""

import torch
from torch.nn import functional as F

from ablations.models import init_linear
from .model_DTGFKAN import GrokFormer_KAN, lambda_init_fn
from .nofo_experimental import optimizer_groups


CANDIDATES = ("node_mean", "residual_fusion", "freq_unit_alpha")


def _normalized_branch(q, k, mean_scaled_values, dropout):
    """Compute a row-normalized positive-kernel mean without an N-by-N matrix."""
    q = F.softplus(q)
    k = F.softplus(k)
    mean_kv = k.transpose(0, 1).matmul(mean_scaled_values)
    mass = q.matmul(k.mean(dim=0)).unsqueeze(-1)
    return q.matmul(dropout(mean_kv)) / mass.clamp_min(1e-8)


def _node_mean_mix(attention, z, layer):
    # Both branches share values. Dividing both the numerator and denominator
    # by N yields an aggregation invariant to repeating every node equally.
    mean_scaled_values = attention.linear_v(z) / z.size(0)
    first = _normalized_branch(attention.linear_q1(z), attention.linear_k1(z),
                               mean_scaled_values, attention.att_dropout)
    second = _normalized_branch(attention.linear_q2(z), attention.linear_k2(z),
                                mean_scaled_values, attention.att_dropout)
    offset = lambda_init_fn(layer)
    gain = (torch.exp((attention.lambda_q1 * attention.lambda_k1).sum().float())
            - torch.exp((attention.lambda_q2 * attention.lambda_k2).sum().float()) + offset)
    mixed = attention.layer_norm(first - gain.to(first.dtype) * second)
    return attention.output_layer((1 - offset) * mixed)


class AccuracyGrokFormer(GrokFormer_KAN):
    def __init__(self, nclass, nfeat, arm, **kwargs):
        if arm not in CANDIDATES:
            raise ValueError("Unknown accuracy candidate: %s" % arm)
        super().__init__(nclass, nfeat, **kwargs)
        self.arm = arm

    def transformer_encoder(self, h, h_fur, layer):
        if self.arm == "freq_unit_alpha":
            return super().transformer_encoder(h, h_fur, layer)
        z = self.mha_norm(h)
        if self.arm == "node_mean":
            mixed = _node_mean_mix(self.mha, z, layer)
        else:
            mixed = self.mha(z, z, z, layer)
        mixed = self.mha_dropout(mixed)
        features = torch.cat((h, mixed, h_fur), dim=-1)
        weights = self.gate_linear(self.gate_norm(features)).softmax(dim=-1)
        # The first gate still competes with the two update gates. In the
        # residual variant it can suppress the updates without shrinking h.
        skip = h if self.arm == "residual_fusion" else h * weights[:, 0:1]
        fused = skip + mixed * weights[:, 1:2] + h_fur * weights[:, 2:3]
        return fused + self.ffn_dropout(self.ffn(self.ffn_norm(fused)))


def build_candidate(arm, cfg, nclass, nfeat, device):
    """Construct and initialize a candidate exactly once, before creating Adam."""
    training_fields = ("lr", "weight_decay", "epoch", "patience")
    kwargs = {key: value for key, value in cfg.items() if key not in training_fields}
    model = AccuracyGrokFormer(nclass, nfeat, arm=arm, **kwargs).to(device)
    model.apply(init_linear)
    if arm == "freq_unit_alpha":
        with torch.no_grad():
            model.alpha.weight.copy_(F.normalize(model.alpha.weight, dim=1))
    return model


def candidate_optimizer_groups(model, arm, weight_decay):
    """Keep Adam's baseline decay except on the raw gaps in the combined arm."""
    if arm != model.arm:
        raise ValueError("Optimizer candidate does not match the model")
    return optimizer_groups(model, weight_decay, no_decay_freq=arm == "freq_unit_alpha")
