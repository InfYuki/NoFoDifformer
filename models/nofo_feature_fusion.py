"""Add a learned projection of low-frequency residuals beside raw Photo features."""
import torch
from torch import nn

from .nofo_headwise import build_candidate as build_headwise


def build_candidate(arm, cfg, nclass, nfeat, device):
    if arm == "headwise":
        return build_headwise("headwise", cfg, nclass, nfeat, device)
    if arm != "feature_fusion" or nfeat % 2 != 0:
        raise ValueError("Feature fusion expects equal raw and residual feature widths")
    model = build_headwise("headwise", cfg, nclass, nfeat // 2, device)
    layer = model.feat_encoder[0]
    weight = layer.weight.detach()
    layer.weight = nn.Parameter(torch.cat((weight, torch.zeros_like(weight)), dim=1))
    layer.in_features = nfeat
    return model
