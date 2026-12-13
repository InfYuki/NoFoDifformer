"""Trainable SciBERT text features, with no classifier or language-model head."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


# BertForPreTraining and BertModel both carry parameters outside the encoder.
# Permit only these exact extra keys. Never load an arbitrary pickled module.
_UNUSED = {
    "pooler.dense.weight", "pooler.dense.bias",
    "cls.predictions.bias", "cls.predictions.decoder.weight", "cls.predictions.decoder.bias",
    "cls.predictions.transform.dense.weight", "cls.predictions.transform.dense.bias",
    "cls.predictions.transform.LayerNorm.weight", "cls.predictions.transform.LayerNorm.bias",
    "cls.seq_relationship.weight", "cls.seq_relationship.bias",
}


def _encoder_state(folder):
    safe = folder / "model.safetensors"
    if safe.is_file():
        from safetensors.torch import load_file
        state = load_file(str(safe), device="cpu")
    else:
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected an unwrapped BERT state dictionary")
    result = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Expected tensor entries in the BERT state dictionary")
        name = key.removeprefix("bert.")
        name = name.replace(".LayerNorm.gamma", ".LayerNorm.weight")
        name = name.replace(".LayerNorm.beta", ".LayerNorm.bias")
        if name in _UNUSED:
            continue
        if name in result or value.device.type != "cpu" or not value.is_floating_point():
            raise ValueError(f"Duplicate or invalid SciBERT parameter {key}")
        result[name] = value.float()
    return result


class _Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, ids):
        # All input belongs to a single segment. Positions start at zero.
        x = self.word_embeddings(ids) + self.token_type_embeddings.weight[0]
        x = self.LayerNorm(x + self.position_embeddings.weight[:ids.size(1)])
        if hasattr(torch, "get_autocast_dtype") and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        return self.dropout(x)


class _SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.dropout = cfg.attention_probs_dropout_prob
        self.query = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.key = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.value = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, x, mask):
        shape = (*x.shape[:2], self.heads, self.head_dim)
        q, k, v = (proj(x).reshape(shape).transpose(1, 2)
                   for proj in (self.query, self.key, self.value))
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.)
        return attended.transpose(1, 2).reshape_as(x)


class _Residual(nn.Module):
    def __init__(self, inputs, cfg):
        super().__init__()
        self.dense = nn.Linear(inputs, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, x, residual):
        y = self.dropout(self.dense(x))
        # Keep the residual stream in the projection dtype under autocast, even
        # on backends that promote LayerNorm to FP32.
        return self.LayerNorm(y + residual.to(y.dtype)).to(y.dtype)


class _BertLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Match the original BERT checkpoint hierarchy exactly.
        self.attention = nn.Module()
        self.attention.self = _SelfAttention(cfg)
        self.attention.output = _Residual(cfg.hidden_size, cfg)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.output = _Residual(cfg.intermediate_size, cfg)

    def forward(self, x, mask):
        x = self.attention.output(self.attention.self(x, mask), x)
        return self.output(F.gelu(self.intermediate.dense(x)), x)


class SciTextEncoder(nn.Module):
    """Load local allenai/scibert_scivocab_uncased on CPU before .to(device).

    Input is a padded int64 tensor [batch, length]. Return the mean of the
    final hidden states of non-padding tokens, including CLS and SEP.
    """

    def __init__(self, folder, gradient_checkpointing=False):
        super().__init__()
        folder = Path(folder)
        cfg = SimpleNamespace(**json.loads((folder / "config.json").read_text(encoding="utf8")))
        if (cfg.model_type != "bert" or cfg.hidden_act != "gelu" or cfg.pad_token_id != 0
                or getattr(cfg, "position_embedding_type", "absolute") != "absolute"
                or getattr(cfg, "is_decoder", False) or cfg.num_hidden_layers < 1
                or cfg.num_attention_heads < 1 or cfg.hidden_size % cfg.num_attention_heads):
            raise ValueError("Expected a bidirectional BERT encoder with absolute positions and pad id 0")
        self.gradient_checkpointing = gradient_checkpointing
        self.max_length = cfg.max_position_embeddings
        # Skip random initialization of a second full copy of the 109M weights
        # on each rank. Strict loading also checks every expected tensor shape.
        with torch.device("meta"):
            self.embeddings = _Embeddings(cfg)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList(_BertLayer(cfg) for _ in range(cfg.num_hidden_layers))
        with torch.device("cpu"):
            state = _encoder_state(folder)
            # Older torch versions can silently accept suffixes on leaf keys.
            expected = self.state_dict().keys()
            if expected != state.keys():
                missing, extra = sorted(expected - state.keys()), sorted(state.keys() - expected)
                raise ValueError(f"SciBERT parameter mismatch, missing={missing}, extra={extra}")
            self.load_state_dict(state, strict=True, assign=True)

    def forward(self, input_ids):
        if (input_ids.dtype != torch.long or input_ids.ndim != 2
                or not 1 <= input_ids.size(1) <= self.max_length):
            raise ValueError(f"Expected int64 [batch, length] with 1 <= length <= {self.max_length}")
        valid = input_ids.ne(0)
        # SDPA True means keep. Avoid all-masked attention for missing text.
        # The original mask still zeros every hidden state of that row at pooling.
        mask = (valid | ~valid.any(1, keepdim=True))[:, None, None, :]
        # Ascend FlashAttentionScore requires the explicit query dimension.
        # Expand once for the entire encoder, with the same key mask at every query.
        mask = mask.expand(-1, 1, input_ids.size(1), -1).contiguous()
        x = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, use_reentrant=False)
            else:
                x = layer(x, mask)
        summed = (x * valid.unsqueeze(-1)).sum(dim=1, dtype=torch.float32)
        return summed / valid.sum(dim=1, keepdim=True, dtype=torch.float32).clamp_min(1)
