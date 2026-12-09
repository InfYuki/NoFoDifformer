"""Head-separated differential attention for class-space NoFo."""

import torch
from torch import nn

from ablations.models import init_linear
from .model_DTGFKAN import (
    Diff_MultiHeadAttention_Optimized,
    GrokFormer_KAN,
    lambda_init_fn,
)


class HeadwiseDifferentialAttention(Diff_MultiHeadAttention_Optimized):
    """Preserve each head's channel width and limit K^T V mixing to that head."""

    def forward(self, q, k, v, layer, attn_bias=None):
        def heads(features):
            return features.reshape(features.size(0), self.num_heads, self.hidden_size).transpose(0, 1)

        value = heads(self.linear_v(v))

        def branch(query, key):
            keys = heads(key(k))
            context = self.att_dropout(keys.transpose(-2, -1) @ value)
            return heads(query(q)) @ context

        initial = lambda_init_fn(layer)
        first = (self.lambda_q1 * self.lambda_k1).sum().float().exp()
        second = (self.lambda_q2 * self.lambda_k2).sum().float().exp()
        coefficient = (first - second + initial).to(q.dtype)
        out = branch(self.linear_q1, self.linear_k1) - coefficient * branch(self.linear_q2, self.linear_k2)
        out = out.transpose(0, 1).reshape(q.size(0), -1)
        return self.output_layer(self.layer_norm(out) * (1 - initial))


class ClasswiseSpectralNoFo(GrokFormer_KAN):
    def __init__(self, nclass, nfeat, **kwargs):
        super().__init__(nclass, nfeat, **kwargs)
        self.channel_delta = nn.Parameter(torch.zeros(self.k, nclass))

    def forward(self, e, u, x):
        h = self.feat_dp2(self.feat_encoder(self.feat_dp1(x)))
        bank = torch.cat(self.eig_encoder(e), dim=1)
        delta = self.channel_delta - self.channel_delta.mean(dim=1, keepdim=True)
        response = self.alpha(bank) + bank @ delta
        ut = u.transpose(0, 1)
        for layer in range(self.nlayer):
            spectral = u @ (response * (ut @ h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
        return h


def build_candidate(arm, cfg, nclass, nfeat, device):
    kwargs = {key: value for key, value in cfg.items()
              if key not in ("lr", "weight_decay", "epoch", "patience")}
    if kwargs.get("norm", "none") != "none":
        raise ValueError("Photo candidates require class-space activations")
    if arm == "classwise":
        model = ClasswiseSpectralNoFo(nclass, nfeat, **kwargs)
    elif arm == "headwise":
        model = GrokFormer_KAN(nclass, nfeat, **kwargs)
        # Reuse the exact projection initialization from the original.
        model.mha.__class__ = HeadwiseDifferentialAttention
    else:
        raise ValueError("Unknown candidate: %s" % arm)
    return model.to(device).apply(init_linear)
