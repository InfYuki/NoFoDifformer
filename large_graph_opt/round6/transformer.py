"""Shared graph-block alternatives for the fourth-round affine and quadratic backbones."""

from types import MethodType

import torch
from torch import nn


VARIANTS = ("swiglu", "residual_block")


class SwiGLU(nn.Module):
    """Match the parameter budget of the backbone FFN, including its biases."""

    @torch.no_grad()
    def __init__(self, old):
        super().__init__()
        first, last = old.layer1, old.layer2
        din, dout = first.in_features, last.out_features
        budget = sum(p.numel() for p in old.parameters())
        width = max(1, round((budget - dout) / (2 * din + dout + 2)))
        self.intermediate_width = width
        self.layer1 = nn.Linear(din, 2 * width)
        self.layer2 = nn.Linear(width, dout)
        self.gelu = nn.SiLU()  # Existing trainer reads the activation through this field.
        self.to(first.weight)

        # Keep matched rows/columns of the initialized gate and output. The new
        # value projection has unit expected variance on the pre-normalized input.
        self.layer1.weight[:width].copy_(first.weight[:width])
        self.layer1.bias[:width].copy_(first.bias[:width])
        nn.init.normal_(self.layer1.weight[width:], std=din ** -.5)
        nn.init.zeros_(self.layer1.bias[width:])
        self.layer2.weight.copy_(last.weight[:, :width])
        self.layer2.bias.copy_(last.bias)

    def forward(self, x):
        gate, value = self.layer1(x).chunk(2, dim=-1)
        return self.layer2(self.gelu(gate) * value)


def _residual_encoder(model, hidden, spectral, layer):
    query = model.mha_norm(hidden)
    attention = model.mha(query, query, query, layer)
    attention_scale, spectral_scale = model.update_scales.unbind()
    # Normalize before dropout so dropout zeros remain zeros. Both updates
    # have an independent gain; the shortcut always has coefficient one.
    attention_update = model.mha_dropout(model.update_norm(attention))
    merged = hidden + attention_scale * attention_update + spectral_scale * model.update_norm(spectral)
    return merged + model.ffn_dropout(model.ffn(model.ffn_norm(merged)))


def attach(model, variant):
    """Install one alternative before optimizer construction and strict replay."""
    if variant == "swiglu":
        model.ffn = SwiGLU(model.ffn).train(model.ffn.training)
    elif variant == "residual_block":
        width = model.linear_encoder.out_features
        del model.gate_norm
        # The common optional trace registers a hook on this attribute. An
        # ungated block has no gate scores to emit, so that hook stays idle.
        model.gate_linear = nn.Identity()
        model.update_norm = nn.LayerNorm(width, elementwise_affine=False)
        model.update_scales = nn.Parameter(model.band_coeff.new_full((2, width), .1))
        model.transformer_encoder = MethodType(_residual_encoder, model)
    else:
        raise ValueError(f"Unsupported Transformer variant {variant!r}")
    return model
