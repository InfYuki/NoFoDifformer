"""Fuse aligned article text into the same input token as the official 128 features."""
import hashlib
import json

import numpy as np
import torch
from torch import nn

from scaled_train import Tables


class TextTables(Tables):
    def __init__(self, args):
        super().__init__(args)
        folder = args.root / args.text_cache
        meta = json.loads((folder / "metadata.json").read_text())
        vocab = args.root / "frontier_scibert_20261212" / "vocab.txt"
        if hashlib.sha256(vocab.read_bytes()).hexdigest() != meta["vocab_sha256"]:
            raise ValueError("Unexpected tokenizer vocabulary")
        if hashlib.sha256((args.terms_cache / "ids.npy").read_bytes()).hexdigest() != meta["id_sha256"]:
            raise ValueError("Text does not use the selected graph node IDs")
        self.tokens = np.load(folder / "tokens.npy", mmap_mode="r", allow_pickle=False)
        if (self.tokens.dtype != np.uint16 or self.tokens.shape != (len(self.map_ids), meta["length"])
                or meta["length"] > 512):
            raise ValueError("Unexpected WordPiece inputs")
        args.tokens_sha256 = meta["tokens_sha256"]
        args.token_length = meta["length"]

    def split(self, name, rank, world, storage_device):
        (x, *others), n = super().split(name, rank, world, storage_device)
        ids = np.load(self.root / (name + ".npy"), mmap_mode="r", allow_pickle=False).reshape(-1)
        rows = np.sort(ids[n * rank // world:n * (rank + 1) // world])
        selected = np.searchsorted(self.map_ids, rows)
        if not np.array_equal(self.map_ids[selected], rows):
            raise ValueError(f"Unmatched text rows for {name}")
        # FP32 exactly represents all uint16 token IDs. The raw encoder separates
        # the IDs before any autocast GEMM or other floating point transformation.
        tokens = torch.from_numpy(self.tokens[selected].astype(np.float32)).to(storage_device)
        return (torch.cat((x, tokens), dim=1), *others), n


class ArticleInput(nn.Module):
    """Single raw token. Classification still goes through the spectral Transformer."""
    def __init__(self, raw, args):
        super().__init__()
        self.raw = raw
        width = raw.out_features
        if args.language_model == "scibert":
            from frontier_scibert import SciTextEncoder
            self.text = SciTextEncoder(args.root / "frontier_scibert_20261212",
                                       gradient_checkpointing=args.text_checkpointing)
            dim = 768
        else:
            dim = 256
            self.text = nn.Embedding(31090, dim, padding_idx=0)
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(args.text_dropout),
                                     nn.Linear(dim, width, bias=False))
        self.scale = args.text_scale

    @property
    def weight(self):
        return self.raw.weight

    def forward(self, packed):
        ids = packed[:, 128:].long().contiguous()
        if isinstance(self.text, nn.Embedding):
            pooled = self.text(ids).sum(dim=1) / ids.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        else:
            pooled = self.text(ids)
        extra = self.project(pooled)
        raw = self.raw(packed[:, :128])
        return raw + self.scale * extra.to(raw.dtype) * ids[:, :1].ne(0).to(raw.dtype)
