"""Controlled changes to the original MAG model's differential attention and input encoder."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ablations.models import init_linear
from models.model_DTGFKAN import lambda_init_fn


class MomentDropout(nn.Dropout):
    """Drop K^T V entries, leaving the appended positive-key total untouched."""

    def forward(self, moments):
        return torch.cat((super().forward(moments[..., :-1]), moments[..., -1:]), dim=-1)


class SplitDiffAttention(nn.Module):
    def __init__(self, original, mode):
        super().__init__()
        self.hidden_size = original.hidden_size
        self.num_heads = original.num_heads
        self.att_size = self.hidden_size // self.num_heads
        if self.hidden_size % self.num_heads or mode not in ("signed", "positive"):
            raise ValueError("Split attention requires width divisible by heads and a supported kernel")
        self.mode = mode
        self.lambda_q1, self.lambda_k1 = original.lambda_q1, original.lambda_k1
        self.lambda_q2, self.lambda_k2 = original.lambda_q2, original.lambda_k2
        # Initialization of every retained coordinate follows the archived model.
        # Truncation preserves its N(0,.01) initialization and draws no new random weights.
        for name in ("linear_q1", "linear_k1", "linear_q2", "linear_k2", "linear_v", "output_layer"):
            layer = getattr(original, name)
            width = self.hidden_size
            if self.num_heads > 1:
                # Construct on meta to avoid perturbing dropout RNG in otherwise matched arms.
                narrow = nn.Linear(width, width, device="meta")
                narrow.weight = nn.Parameter(layer.weight[:width, :width].detach().clone().contiguous())
                narrow.bias = nn.Parameter(layer.bias[:width].detach().clone())
                layer = narrow
            setattr(self, name, layer)
        self.layer_norm = original.layer_norm if self.num_heads == 1 else nn.LayerNorm(
            self.hidden_size, eps=original.layer_norm.eps, device=self.lambda_q1.device, dtype=self.lambda_q1.dtype)
        self.att_dropout = (MomentDropout(original.att_dropout.p) if mode == "positive" else original.att_dropout)

    def split(self, x):
        return x.reshape(len(x), self.num_heads, self.att_size).transpose(0, 1)

    def branch(self, query, key, values):
        q, k = self.split(query), self.split(key)
        if self.mode == "positive":
            # ELU(x)+1, with exp(x) on the negative branch to avoid cancellation.
            q = torch.where(q >= 0, q + 1, torch.exp(q.clamp(max=0)))
            k = torch.where(k >= 0, k + 1, torch.exp(k.clamp(max=0)))
        kv = torch.bmm(k.transpose(1, 2), values)
        if self.mode == "signed":
            return torch.bmm(q, self.att_dropout(kv))
        # sampled.forward applies its N/B hook to the combined summary. Thus the
        # same scale acts on numerator and denominator; missing coordinates incur no dropout on the latter.
        moments = self.att_dropout(torch.cat((kv, k.sum(1).unsqueeze(-1)), -1))
        numerator = torch.bmm(q, moments[..., :-1].contiguous())
        denominator = torch.bmm(q, moments[..., -1:].contiguous())
        return numerator / denominator.clamp_min(1.e-8)

    def forward(self, q, k, v, layer, attn_bias=None):
        values = self.split(self.linear_v(v))
        first = self.branch(self.linear_q1(q), self.linear_k1(k), values)
        second = self.branch(self.linear_q2(q), self.linear_k2(k), values)
        offset = lambda_init_fn(layer)
        l1 = torch.exp((self.lambda_q1 * self.lambda_k1).sum().float()).type_as(q)
        l2 = torch.exp((self.lambda_q2 * self.lambda_k2).sum().float()).type_as(q)
        result = (first - (l1 - l2 + offset) * second).transpose(0, 1).reshape(len(q), self.hidden_size)
        return self.output_layer(self.layer_norm(result) * (1 - offset))


def adapt(net, cfg):
    if cfg["attention"] != "original":
        net.mha = SplitDiffAttention(net.mha, cfg["attention"])
    if cfg["input_encoder"] == "gelu":
        linear = net.linear_encoder
        second = nn.Linear(cfg["width"], cfg["width"], device=linear.weight.device, dtype=linear.weight.dtype)
        init_linear(second)
        net.linear_encoder = nn.Sequential(linear, nn.GELU(), second)
    return net


def run(args):
    from large_graph_opt.mag import train as base
    from large_graph_opt.mag_paper import sampled, train as paper

    if args.action == "train":
        if args.out.exists():
            raise FileExistsError(args.out)
        cfg = {k: v for k, v in vars(args).items() if k not in ("data", "basis", "out", "device", "action")}
        cfg.update(architecture="original", view="full", quadratic=False,
                   train_sampling="Uniform permutation of all entities; exact full-graph validation and test",
                   global_sum_scale="N/B on sampled spectral sums and attention moments, including positive denominator")
        if (min(cfg[k] for k in ("width", "heads", "depth", "dim", "num_layers", "k", "num_freq", "batch_size",
                                 "epochs", "patience")) < 1 or cfg["width"] < cfg["heads"] or cfg["dim"] % 2
                or cfg["attention"] != "original" and cfg["width"] % cfg["heads"]
                or not 0 <= cfg["seed"] < 2**32 or not 0 < cfg["lr"] < math.inf or not 0 <= cfg["decay"] < math.inf
                or not 0 < cfg["omega"] < math.inf or not 0 <= cfg["delta_min"] < math.inf
                or any(not 0 <= cfg[k] < 1 for k in ("feature_dropout", "prop_dropout", "dropout"))):
            raise ValueError("Invalid model, sampling or optimizer settings")
    else:
        ckpt, lock = paper.load_locked(args.out)
        cfg = ckpt["config"]
    meta = paper.read(args.data / "metadata.json")
    if (meta["dataset"], meta["split"], meta["num_classes"]) != ("ogbn-mag", "time", 349):
        raise ValueError("Expected the official MAG time split")
    if any(k in meta for k in ("supervision", "typed_classes", "class_tokens", "distillation")) or (
            "paper_input" in meta and meta["paper_input"]["labels_opened"] != []):
        raise ValueError("Expected attribute-only input features")
    device = base.resolve_device(args.device)
    base.seed_everything(cfg["seed"], device)
    x = base.tensor(args.data / "full/x.npy", device)
    e, u = [base.tensor(args.basis / (k + ".npy"), device) for k in ("e", "u")]
    if (x.ndim != 2 or e.ndim != 1 or u.shape != (len(x), len(e)) or
            len(x) != sum(meta["num_nodes_by_type"].values()) or meta["offsets"]["paper"] != 0):
        raise ValueError("Expected all MAG entities with contiguous paper rows first")
    net = paper.build(cfg, x.shape[1], device)
    if any(hasattr(net, key) for key in ("band_coeff", "depth_logits", "quadratic_gain")):
        raise ValueError("Expected the archived original backbone")
    net = adapt(net, cfg)
    identity = paper.inputs(args, cfg, meta, net)
    if (len(x), len(e)) != (identity["nodes"], identity["rank"]):
        raise ValueError("Basis dimensions differ from its diagnostics")
    if cfg["rank"] is not None:
        rank = cfg["rank"]
        if not 1 <= rank <= len(e):
            raise ValueError("Requested rank outside cached eigensystem")
        lo, hi = (rank + 1) // 2, rank // 2
        cols = list(range(lo)) + list(range(len(e) - hi, len(e)))
        use = torch.tensor(cols, device=device)
        e, u = e.index_select(0, use), u.index_select(1, use)
        identity.update(basis_rank=identity["rank"], rank=rank, selected_columns=cols)
    identity.update(full_trainer_sha256=identity["train_source_sha256"],
                    sampled_trainer_sha256=base.digest(Path(sampled.__file__)),
                    train_source_sha256=base.digest(Path(__file__)))
    valid = base.load_split(args.data, "valid", meta, device)
    if args.action == "train":
        train = base.load_split(args.data, "train", meta, device)
        return sampled.fit(args, cfg, net, x, e, u, train, valid, identity)
    if identity != paper.read(args.out / "inputs.json"):
        raise ValueError("Locked graph, eigensystem, features or model source differs")
    net.load_state_dict(ckpt["state"], strict=True)
    replay, pred = sampled.measured(net, x, e, u, valid)
    if (replay["hits"] != lock["validation_hits"] or replay["count"] != lock["validation_count"] or
            not np.array_equal(pred, np.load(args.out / "valid_predictions.npy", allow_pickle=False))):
        raise ValueError("Full-graph validation replay differs from the lock")
    result, pred = sampled.measured(net, x, e, u, base.load_split(args.data, "test", meta, device))
    path = args.out / "test_predictions.npy"
    sampled.save_array(path, pred)
    result.update(epoch=lock["epoch"], split="test", checkpoint_sha256=lock["checkpoint_sha256"],
                  validation_replay=replay, predictions_sha256=base.digest(path),
                  test_inputs=meta["splits"]["test"], lock_sha256=base.digest(args.out / "lock.json"),
                  **base.resources(device))
    base.write_json(args.out / "test.json", result)
    print(json.dumps(result), flush=True)


def parser():
    from large_graph_opt.mag_paper import sampled
    p = sampled.parser()
    p.description = __doc__
    p.add_argument("--attention", choices=("original", "signed", "positive"), default="signed")
    p.add_argument("--input-encoder", choices=("linear", "gelu"), default="linear")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
