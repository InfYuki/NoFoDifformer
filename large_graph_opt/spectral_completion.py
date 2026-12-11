"""Extend the learned frequency response beyond cached modes using a polynomial in L."""
from types import MethodType

import numpy as np
import torch
from torch import nn


def install_completion(model, adjacency, eigenvalues, degree):
    """Preserve the learned response on U. Add a gated Chebyshev interpolant on its complement."""
    device = model.band_coeff.device
    coo = adjacency.tocoo()
    invsqrt = np.maximum(1, np.diff(adjacency.indptr)).astype(np.float64) ** -.5
    edge_weight = torch.from_numpy((invsqrt[coo.row] * invsqrt[coo.col]).astype(np.float32)).to(device)[:, None]
    row, col = (torch.from_numpy(v.astype(np.int64)).to(device) for v in (coo.row, coo.col))

    def apply_adj(h):
        return torch.zeros_like(h).index_add_(0, row, h[col] * edge_weight)

    class SymmetricPropagation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h):
            return apply_adj(h)

        @staticmethod
        def backward(ctx, gradient):
            return apply_adj(gradient.contiguous())

    count = degree + 1
    angles = np.pi * (np.arange(count) + .5) / count
    points = torch.tensor(1 + np.cos(angles), dtype=torch.float32, device=device)
    matrix = (2 / count) * np.cos(np.outer(np.arange(count), angles))
    matrix[0] *= .5
    dct = torch.tensor(matrix, device=device, dtype=torch.float32)
    cached = np.polynomial.chebyshev.chebvander(eigenvalues.cpu().double().numpy() - 1, degree)
    cached = torch.as_tensor(cached, dtype=torch.float32, device=device)
    model.completion_gain = nn.Parameter(model.band_coeff.new_zeros(model.band_coeff.shape[1]))

    def forward(self, e, u, x):
        h = self.linear_encoder(self.feat_dp1(x))
        depths = self.depth_logits.softmax(0)
        output = depths[0] * h
        shared = self.alpha(torch.cat(self.eig_encoder(e), dim=1))
        samples = self.alpha(torch.cat(self.eig_encoder(points), dim=1))
        coef = dct @ samples
        low_poly = cached @ coef
        gain = self.completion_gain.tanh()
        lo, hi = self.band_coeff.unbind()
        for layer in range(self.nlayer):
            adjacent = SymmetricPropagation.apply(h)
            spectral = .5 * ((lo + hi) * h + (lo - hi) * adjacent)
            low_features = u.T @ h
            spectral = spectral + u @ ((shared - gain * low_poly) * low_features)
            old, current = h, -adjacent
            polynomial = coef[0] * old + coef[1] * current
            for i in range(2, count):
                old, current = current, -2 * SymmetricPropagation.apply(current) - old
                polynomial = polynomial + coef[i] * current
            spectral = spectral + gain * polynomial
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
            output = output + depths[layer + 1] * h
        return self.classify(self.feat_dp2(output))
    model.forward = MethodType(forward, model)
