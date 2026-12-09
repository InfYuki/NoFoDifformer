"""Opt-in experimental controls for the DTGFKAN model."""

import torch
from torch.nn import functional as F

from .model_DTGFKAN import GrokFormer_KAN


def _zero_queries(module, inputs, output):
    # Keep both dropout draws so downstream masks stay paired across arms.
    return torch.zeros_like(output)


class ExperimentalGrokFormer(GrokFormer_KAN):
    def __init__(self, *args, disable_second_term=False, unit_alpha=False, **kwargs):
        super().__init__(*args, **kwargs)
        if disable_second_term:
            self.mha.linear_q2.register_forward_hook(_zero_queries)
        if unit_alpha:
            with torch.no_grad():
                weight = self.alpha.weight
                weight.copy_(F.normalize(weight, dim=1))


def optimizer_groups(model, weight_decay, no_decay_freq=False):
    """Return optimizer groups with optional zero decay on raw frequency gaps."""
    if not no_decay_freq:
        return [{"params": list(model.parameters()), "weight_decay": weight_decay}]

    gaps = list(model.eig_encoder.freq_deltas_layers)
    gap_ids = {id(parameter) for parameter in gaps}
    remaining = [p for p in model.parameters() if id(p) not in gap_ids]
    return [
        {"params": remaining, "weight_decay": weight_decay},
        {"params": gaps, "weight_decay": 0.0},
    ]
