"""Roman-empire diagnosis. Testing requires an explicitly locked arm and checkpoint."""
import argparse
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from scripts.official_data import load_official_data
from scripts.train import build_training_model
from utils import seed_everything


def install_full_band(model, edges_path, nodes, device, omit_shared=False, polynomial=False):
    """Apply the model's affine response exactly to the same undirected Laplacian."""
    from scripts.prepare_large_graphs import laplacian
    with np.load(edges_path) as archive:
        lap, _ = laplacian(archive["edges"], nodes)
    adj = (sp.eye(nodes, format="csr") - lap).tocoo()
    adj.eliminate_zeros()
    row, col = (torch.as_tensor(v.astype(np.int64), device=device) for v in (adj.row, adj.col))
    value = torch.as_tensor(adj.data.astype(np.float32), device=device).unsqueeze(1)
    def propagate(h):
        return torch.zeros_like(h).index_add(0, row, h.index_select(0, col) * value)
    if polynomial:
        angles = (np.arange(4) + .5) * np.pi / 4
        points = torch.as_tensor(1 + np.cos(angles), device=device, dtype=torch.float32)
        transform = np.cos(np.outer(np.arange(4), angles)) * .5
        transform[0] *= .5
        transform = torch.as_tensor(transform, device=device, dtype=torch.float32)

    def forward(self, e, u, x):
        raw = self.feat_dp1(x)
        h = self.feat_dp2(self.feat_encoder(raw)) if self.norm == "none" else self.linear_encoder(raw)
        depth = self.depth_logits.softmax(0)
        output = depth[0] * h
        shared = self.alpha(torch.cat(self.eig_encoder(points if polynomial else e), dim=1))
        if polynomial:
            coef = (transform @ shared).flatten()
        lo, hi = self.band_coeff.unbind()
        for layer in range(self.nlayer):
            neighbors = propagate(h)
            spectral = ((lo + hi) * h + (lo - hi) * neighbors) * .5
            if polynomial:
                # T_j(L-I), with L-I = -D^(-1/2) A D^(-1/2).
                t1 = -neighbors
                t2 = -2 * propagate(t1) - h
                t3 = -2 * propagate(t2) - t1
                spectral = spectral + coef[0]*h + coef[1]*t1 + coef[2]*t2 + coef[3]*t3
            elif not omit_shared:
                spectral = spectral + u @ (shared * (u.T @ h))
            h = self.transformer_encoder(h, self.prop_dropout(spectral), layer)
            output = output + depth[layer + 1] * h
        return output if self.norm == "none" else self.classify(self.feat_dp2(output))
    model.forward = MethodType(forward, model)


def separate_attention_heads(module):
    """Keep projections, readout, lambda, normalization and dropout; remove cross-head products."""
    from models.model_DTGFKAN import lambda_init_fn
    def forward(self, q, k, v, layer, attn_bias=None):
        def heads(projected):
            return projected.reshape(-1, self.num_heads, self.hidden_size).transpose(0, 1)
        values = heads(self.linear_v(v))
        def attend(query, key):
            kv = heads(key).transpose(1, 2).bmm(values)
            return heads(query).bmm(self.att_dropout(kv))
        lam0 = lambda_init_fn(layer)
        lam = (self.lambda_q1 @ self.lambda_k1).exp() - (self.lambda_q2 @ self.lambda_k2).exp() + lam0
        h = attend(self.linear_q1(q), self.linear_k1(k)) - lam * attend(self.linear_q2(q), self.linear_k2(k))
        h = h.transpose(0, 1).reshape(len(q), -1)
        return self.output_layer(self.layer_norm(h) * (1 - lam0))
    module.forward = MethodType(forward, module)


def graph_features(x, edge_file, arm):
    with np.load(edge_file) as archive:
        edges = archive["edges"]
    src, dst = edges.T
    n = len(x)
    adj = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    adj.data.fill(1)
    def average(a):
        degree = np.maximum(np.asarray(a.sum(axis=1)), 1)
        return torch.from_numpy(np.asarray(a @ x.numpy() / degree))
    if arm == "undirected":
        mean = average(adj.maximum(adj.T))
        return torch.cat([x, mean, mean], dim=1)
    incoming, outgoing = average(adj.T), average(adj)
    if arm == "shuffled":
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1907))
        incoming, outgoing = incoming[perm], outgoing[perm]
    return torch.cat([x, incoming, outgoing], dim=1)


def run(a, split_id):
    data = a.root / "data"
    device = resolve_device(a.device)
    seed = 42 + split_id
    seed_everything(seed, device)
    (e, u, x, y), (tr, va, test_indices) = load_official_data("roman-empire", data / "nofo_cache", split_id)
    if a.arm in {"directed", "undirected", "shuffled", "directed_zero"}:
        x = graph_features(x, data / "roman_empire.npz", a.arm)
    if a.arm in {"mixed", "high", "low256"}:
        with np.load(a.root / (a.arm + ".npz")) as archive:
            e, u = (torch.from_numpy(archive[k]) for k in ("e", "u"))
    if a.arm in {"zero", "directed_zero"}:
        u = torch.zeros_like(u)
    cfg = SimpleNamespace(architecture="original" if a.arm == "original" else "band_residual", optimization="original", nlayer=3,
                          hidden_dim=18 if a.arm == "full_hidden18" else 128, dim=16, nheads=2, k=3, num_layers=1, num_freq=8,
                          Omega=50., delta_min=.25, weight_penalty=1e-4, tran_dropout=.4,
                          feat_dropout=.1 if a.arm == "drop" else .3, prop_dropout=0.,
                          norm="layer" if a.arm in {"hidden", "full_hidden", "full_hidden18"} else "none")
    model = build_training_model(cfg, int(y.max()) + 1, x.shape[1], device)
    if a.arm in {"full_band", "affine_only", "full_heads", "full_hidden", "full_hidden18", "poly3"}:
        install_full_band(model, data / "roman_empire.npz", len(x), device,
                          omit_shared=a.arm == "affine_only", polynomial=a.arm == "poly3")
    if a.arm in {"heads", "full_heads"}:
        separate_attention_heads(model.mha)
    if a.arm == "gelu":
        model.feat_encoder[1] = nn.GELU()
    e, u, x, y, tr, va = [torch.as_tensor(t).to(device) for t in (e, u, x, y, tr, va)]
    lr = .003 if a.arm == "lr" else .01
    opt_cls = torch.optim.AdamW if a.arm == "adamw" else torch.optim.Adam
    optimizer = opt_cls(optimizer_groups(model, 5e-4, no_decay_freq=False), lr=lr, weight_decay=5e-4)
    best, min_loss, stale, trace = -1., math.inf, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(e, u, x)[tr], y[tr])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(e, u, x)
            val_loss = F.cross_entropy(logits[va], y[va]).item()
            acc = (logits[va].argmax(1) == y[va]).float().mean().item()
            if not math.isfinite(val_loss):
                raise ArithmeticError(f"nonfinite validation loss in epoch {epoch}")
            if acc > best:
                best, best_epoch = acc, epoch
                train_acc = (logits[tr].argmax(1) == y[tr]).float().mean().item()
                if a.save:
                    torch.save(model.state_dict(), a.output / f"{a.arm}-{split_id}.pt")
        if epoch == 1 or epoch % 25 == 0:
            trace.append([epoch, loss.item(), val_loss, acc])
        if val_loss < min_loss:
            min_loss, stale = val_loss, 0
        else:
            stale += 1
        if stale == a.patience:
            break
    out = dict(arm=a.arm, split=split_id, seed=seed, epochs=epoch, best_epoch=best_epoch,
               train=train_acc, valid=best, min_val_loss=min_loss, config=vars(cfg),
               optimizer=opt_cls.__name__, lr=lr, weight_decay=5e-4, budget=a.epochs,
               patience=a.patience, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               trace_columns=["epoch", "training_loss", "validation_loss", "validation_accuracy"], trace=trace)
    if a.test_locked:
        model.load_state_dict(torch.load(a.output / f"{a.arm}-{split_id}.pt", map_location=device, weights_only=True))
        test = torch.as_tensor(test_indices, device=device)
        with torch.no_grad():
            out["test"] = (model(e, u, x)[test].argmax(1) == y[test]).float().mean().item()
    (a.output / f"{a.arm}-{split_id}.json").write_text(json.dumps(out, indent=2))
    print(a.arm, split_id, best_epoch, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--arm", choices="base original zero mixed high low256 gelu lr adamw drop hidden directed undirected shuffled directed_zero full_band affine_only heads full_heads full_hidden full_hidden18 poly3".split(), required=True)
    p.add_argument("--splits", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=300)
    p.add_argument("--save", action="store_true")
    p.add_argument("--test-locked", action="store_true", help="Evaluate the frozen full_band arm once per split")
    args = p.parse_args()
    if args.test_locked and (not args.save or args.arm != "full_band"):
        p.error("--test-locked requires --arm full_band --save")
    args.output.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        run(args, split)
