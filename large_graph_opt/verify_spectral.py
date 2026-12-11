"""Small-graph check of the sparse complement against its dense spectral definition."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse

from large_graph_opt.features import undirected_adjacency
from large_graph_opt.independent_blocks import untie_blocks
from large_graph_opt.spectral_completion import install_completion
from scripts.train import build_training_model


def main():
    torch.manual_seed(135)
    edges = np.array([(i, i+1) for i in range(10)] + [(0, 2), (3, 9), (1, 5), (1, 7)])
    adj = undirected_adjacency(edges, 12)
    norm = sparse.diags(np.maximum(1, np.diff(adj.indptr))**-.5)
    eig, basis = np.linalg.eigh(np.eye(12) - (norm @ adj @ norm).toarray())
    E, U = torch.tensor(eig, dtype=torch.float32), torch.tensor(basis, dtype=torch.float32)
    e, u = E[:3], U[:, :3]
    cfg = SimpleNamespace(architecture="band_residual", optimization="original", nlayer=3,
                          hidden_dim=8, dim=16, nheads=2, k=3, num_layers=1, num_freq=8,
                          Omega=50., delta_min=.25, weight_penalty=1e-4, tran_dropout=0.,
                          feat_dropout=0., prop_dropout=0., norm="layer")
    net = build_training_model(cfg, 3, 6, torch.device("cpu")).eval()
    ref = deepcopy(net)
    install_completion(net, adj, e, 3)
    with torch.no_grad():
        net.completion_gain.copy_(torch.linspace(-.7,.7,8))
    gain_param = net.completion_gain.detach().clone().requires_grad_(True)
    x = torch.randn(12, 6, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = net(e, u, x)
    # Compute the interpolant coefficients independently by solving T c = h.
    k = np.arange(4)
    nodes = np.cos((k+.5)*np.pi/4)
    table = torch.tensor(np.polynomial.chebyshev.chebvander(nodes, 3), dtype=torch.float32)
    points = torch.tensor(1+nodes, dtype=torch.float32)
    sample = ref.alpha(torch.cat(ref.eig_encoder(points), 1))
    coef = torch.linalg.solve(table, sample)
    vand = torch.tensor(np.polynomial.chebyshev.chebvander(eig-1, 3), dtype=torch.float32)
    learned = torch.cat((ref.alpha(torch.cat(ref.eig_encoder(e), 1)).expand(-1, 8),
                         (vand[3:] @ coef) * gain_param.tanh()), 0)
    lo, hi = ref.band_coeff.unbind()
    multiplier = (1-E[:,None]*.5)*lo + E[:,None]*.5*hi + learned
    h = ref.linear_encoder(x_ref)
    depth = ref.depth_logits.softmax(0)
    expected = depth[0]*h
    for layer in range(ref.nlayer):
        h = ref.transformer_encoder(h, U @ (multiplier * (U.T @ h)), layer)
        expected = expected + depth[layer+1]*h
    expected = ref.classify(expected)
    upstream = torch.randn_like(out)
    out.backward(upstream)
    expected.backward(upstream)
    params = dict(ref.named_parameters())
    errors = dict(logits=(out-expected).abs().max().item(),
                  input_gradient=(x.grad-x_ref.grad).abs().max().item(),
                  gain_gradient=(net.completion_gain.grad-gain_param.grad).abs().max().item(),
                  parameter_gradients=max((p.grad-params[n].grad).abs().max().item() for n,p in net.named_parameters()
                                          if n in params and p.grad is not None))
    with torch.no_grad():
        untie_blocks(net)
        errors["untied_initial_logits"] = (net(e,u,x)-out).abs().max().item()
    if max(errors.values()) > 1e-4:
        raise ArithmeticError(errors)
    print(json.dumps(errors))


if __name__ == "__main__":
    main()
