"""Validation-only branch diagnostics for archived full-band models."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.features import degree_features, undirected_adjacency
from models.model_DTGFKAN import lambda_init_fn
from nofo_device import resolve_device
from roman_diagnostics.run import install_full_band
from scripts.official_data import load_official_data
from scripts.train import build_training_model


def distribution(v):
    v = np.asarray(v.detach().float().cpu())
    return dict(zip(("p10", "median", "p90"), np.quantile(v, [.1, .5, .9]).tolist()))


def inspect(net, x, e, u, propagate, val, mask):
    x = x.clone() if mask in {"degree", "neighbor", "structure"} else x
    if mask == "degree":
        x[:, -22:-11] = 0
    elif mask == "neighbor":
        x[:, -11:] = 0
    elif mask == "structure":
        x[:, -22:] = 0
    h = net.linear_encoder(x)
    depth = net.depth_logits.softmax(0)
    response = net.alpha(torch.cat(net.eig_encoder(e), dim=1))
    lo, hi = net.band_coeff.unbind()
    output = depth[0] * h
    stats = []
    for i in range(net.nlayer):
        projected = u.T @ h
        affine = .5 * ((lo + hi) * h + (lo - hi) * propagate(h))
        shared = u @ (response * projected)
        filtered = affine if mask == "shared" else affine + shared
        att = net.mha
        q = net.mha_norm(h)
        v = att.linear_v(q)
        c0 = lambda_init_fn(i)
        lam = ((att.lambda_q1 * att.lambda_k1).sum().float().exp()
               - (att.lambda_q2 * att.lambda_k2).sum().float().exp()).type_as(q) + c0
        a1 = att.linear_q1(q) @ (att.linear_k1(q).T @ v)
        a2 = lam * (att.linear_q2(q) @ (att.linear_k2(q).T @ v))
        delta = a1 if mask == "second" else a1 - a2
        a = att.output_layer(att.layer_norm(delta) * (1 - c0))
        gates = net.gate_linear(net.gate_norm(torch.cat([h, a, filtered], -1))).softmax(-1)
        if mask == "none":
            stats.append(dict(
                projection_energy=(projected.square().sum()/h.square().sum().clamp_min(1e-20)).item(),
                affine_norm=distribution(affine[val].norm(dim=1)),
                shared_norm=distribution(shared[val].norm(dim=1)),
                gated_affine_norm=distribution(affine[val].norm(dim=1)*gates[val, 2]),
                gated_shared_norm=distribution(shared[val].norm(dim=1)*gates[val, 2]),
                attention_norms=[distribution(t[val].norm(dim=1)) for t in (a1, a2, delta)],
                gate_mean=gates[val].mean(0).tolist(), coefficient=lam.item(),
            ))
        h = gates[:, :1]*h + gates[:, 1:2]*a + gates[:, 2:]*filtered
        h = h + net.ffn(net.ffn_norm(h))
        output = output + depth[i+1] * h
    return net.classify(output)[val], stats


def main(a):
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    ds = state["dataset"]
    (e, u, x, y), (tr, va, _) = load_official_data(ds, a.root / "nofo_cache", state["split"])
    cpu_val_labels = y[va].numpy()
    with np.load(a.edges) as raw:
        graph = undirected_adjacency(raw["edges"], len(x))
    degree = np.diff(graph.indptr)
    x = torch.cat([x, torch.from_numpy(degree_features(graph))], dim=1)
    x = (x - x[tr].mean(0)) / x[tr].std(0).clamp_min(1e-6)
    device = resolve_device(a.device)
    model = build_training_model(SimpleNamespace(**state["model"]), int(y.max()) + 1, x.shape[1], device)
    model.load_state_dict(state["weights"])
    model.eval()
    install_full_band(model, a.edges, len(x), device)
    coo = graph.tocoo()
    scale = np.maximum(degree, 1).astype(np.float64)**-.5
    row, col, weight = [torch.as_tensor(t, device=device) for t in
                        (coo.row.astype(np.int64), coo.col.astype(np.int64),
                         (scale[coo.row]*scale[coo.col]).astype(np.float32))]
    def propagate(h):
        return torch.zeros_like(h).index_add_(0, row, h[col]*weight[:, None])
    x, e, u, y, val = [torch.as_tensor(t, device=device) for t in (x, e, u, y, va)]
    cut = np.unique(np.quantile(degree[tr], [.25, .5, .75]))
    groups = dict(degree=np.searchsorted(cut, degree[va], side="left"), label=cpu_val_labels)
    if ds == "ogbn-arxiv":
        year = a.root / "arxiv/raw/node_year.csv.gz"
        if not year.exists():
            year = a.root / "node_year.csv.gz"
        groups["year"] = np.loadtxt(year, dtype=np.int64, delimiter=",").reshape(-1)[va]
    with torch.no_grad():
        baseline, layers = inspect(model, x, e, u, propagate, val, "none")
        reference = model(e, u, x)[val]
        torch.testing.assert_close(baseline, reference, atol=1e-4, rtol=1e-4)
        baseline_ok = (reference.argmax(1) == y[val]).cpu().numpy()
        arms = {}
        for name in ("none", "degree", "neighbor", "structure", "shared", "second"):
            logits = reference if name == "none" else inspect(model, x, e, u, propagate, val, name)[0]
            ok = (logits.argmax(1) == y[val]).cpu().numpy()
            groups_out = {}
            for key, labels in groups.items():
                groups_out[key] = {
                    int(g): dict(n=int((labels==g).sum()), hits=int(ok[labels==g].sum()))
                    for g in np.unique(labels)
                }
            arms[name] = dict(correct=int(ok.sum()), loss=F.cross_entropy(logits, y[val]).item(),
                              confidence=distribution(logits.softmax(1).amax(1)), groups=groups_out,
                              transitions=[int(t.sum()) for t in
                                           (baseline_ok & ok, baseline_ok & ~ok, ~baseline_ok & ok, ~baseline_ok & ~ok)])
        frequencies = torch.cat([model.eig_encoder._construct_freqs(i) for i in range(model.eig_encoder.num_layers)])
        h = model.alpha(torch.cat(model.eig_encoder(e), dim=1))
        spectral = dict(response_range=[h.min().item(), h.max().item()],
                        mapped_frequency_saturation_pct=100*(1-(frequencies/model.eig_encoder.Omega).square()<1e-3).float().mean().item())
    if a.gradients:
        named = [(name, tensor) for name, tensor in model.eig_encoder.named_parameters()
                 if "freq" in name and tensor.requires_grad]
        loss = F.cross_entropy(model(e, u, x)[val], y[val])
        grads = torch.autograd.grad(loss, [tensor for _, tensor in named], allow_unused=True)
        spectral["validation_frequency_gradients"] = {
            name: None if grad is None else dict(norm=grad.norm().item(),
                                                 nonzero=int(grad.count_nonzero().item()))
            for (name, _), grad in zip(named, grads)
        }
    result = dict(dataset=ds, split=state["split"], seed=state["seed"], total=len(va), layers=layers,
                  arms=arms, degree_cut=cut.tolist(), spectral=spectral,
                  transition_order=["both_correct", "baseline_only", "candidate_only", "both_wrong"],
                  max_logit_error=(baseline-reference).abs().max().item())
    a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "root", "edges", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gradients", action="store_true", help="Also measure gradients of validation cross-entropy")
    main(p.parse_args())
