"""Photo candidate with unit-norm query and key vectors within each head."""
from torch.nn import functional as F

from .nofo_headwise import HeadwiseDifferentialAttention, build_candidate as build_headwise
from .model_DTGFKAN import lambda_init_fn


class NormalizedHeadwiseAttention(HeadwiseDifferentialAttention):
    def forward(self, q, k, v, layer, attn_bias=None):
        def heads(features):
            return features.reshape(features.size(0), self.num_heads, self.hidden_size).transpose(0, 1)

        value = heads(self.linear_v(v))

        def branch(query, key):
            keys = F.normalize(heads(key(k)), dim=-1, eps=1e-6)
            queries = F.normalize(heads(query(q)), dim=-1, eps=1e-6)
            return queries @ self.att_dropout(keys.transpose(-2, -1) @ value)

        initial = lambda_init_fn(layer)
        first = (self.lambda_q1 * self.lambda_k1).sum().float().exp()
        second = (self.lambda_q2 * self.lambda_k2).sum().float().exp()
        coefficient = (first - second + initial).to(q.dtype)
        out = branch(self.linear_q1, self.linear_k1) - coefficient * branch(self.linear_q2, self.linear_k2)
        out = out.transpose(0, 1).reshape(q.size(0), -1)
        return self.output_layer(self.layer_norm(out) * (1 - initial))


def build_candidate(arm, cfg, nclass, nfeat, device):
    if arm not in ('headwise', 'normalized'):
        raise ValueError('Unknown attention candidate: %s' % arm)
    model = build_headwise("headwise", cfg, nclass, nfeat, device)
    if arm == "normalized":
        model.mha.__class__ = NormalizedHeadwiseAttention
    return model
