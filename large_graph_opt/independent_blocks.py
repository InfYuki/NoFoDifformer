"""Untie the graph blocks while preserving their initial deterministic forward pass."""
from copy import deepcopy
from types import MethodType

from torch import nn


def untie_blocks(model):
    block_fn = type(model).transformer_encoder
    fields = ("mha_norm", "mha", "mha_dropout", "gate_norm", "gate_linear",
              "ffn_norm", "ffn", "ffn_dropout")
    blocks = nn.ModuleList()
    for _ in range(1, model.nlayer):
        block = nn.Module()
        for name in fields:
            setattr(block, name, deepcopy(getattr(model, name)))
        blocks.append(block)
    model.additional_blocks = blocks

    def transformer_encoder(self, h, spectral, layer):
        block = self if layer == 0 else self.additional_blocks[layer - 1]
        return block_fn(block, h, spectral, layer)
    model.transformer_encoder = MethodType(transformer_encoder, model)
