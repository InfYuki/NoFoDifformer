"""CPU forward and gradient checks for the six round-two configurations."""
from copy import deepcopy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from large_graph_opt.round2.operators import install_variant
from scripts.prepare_large_graphs import laplacian
from scripts.train import build_training_model


def dense_forward(model, eigenvalues, basis, x):
    h = model.linear_encoder(x)
    depth = model.depth_logits.softmax(0)
    output = depth[0] * h
    lo, hi = model.band_coeff.unbind()
    mu = eigenvalues[:, None]
    shared = model.alpha(torch.cat(model.eig_encoder(eigenvalues[:3]), dim=1))
    shared = torch.cat((shared, torch.zeros_like(mu[3:])), dim=0)
    response = (1 - mu / 2) * lo + mu / 2 * hi + mu * (2 - mu) * model.quadratic_gain + shared
    for layer in range(model.nlayer):
        h = model.transformer_encoder(h, basis @ (response * (basis.T @ h)), layer)
        output = output + depth[layer + 1] * h
    return model.classify(output)


def main():
    torch.manual_seed(153)
    device = torch.device("cpu")
    edges = np.array([(0, 1), (0, 1), (1, 2), (2, 3), (0, 3), (3, 4), (1, 1)])
    eig, vec = np.linalg.eigh(laplacian(edges, 6)[0].toarray())
    eigenvalues = torch.tensor(eig, dtype=torch.float32)
    basis = torch.tensor(vec, dtype=torch.float32)
    e, u = eigenvalues[:3], basis[:, :3]
    x = torch.randn(6, 28, requires_grad=True)
    cfg = SimpleNamespace(architecture="band_residual", optimization="original", nlayer=3,
                          hidden_dim=8, dim=16, nheads=2, k=3, num_layers=1, num_freq=8,
                          Omega=50., delta_min=.25, weight_penalty=1e-4, tran_dropout=.4,
                          feat_dropout=.3, prop_dropout=0., norm="layer")
    original = build_training_model(cfg, 3, x.shape[-1], device).eval()
    variants = {}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "edges.npz"
        np.savez(source, edges=edges)
        for arm in ("baseline", "affine_only", "frozen_freq", "layer_affine", "structure_dropout", "quadratic"):
            model = deepcopy(original)
            install_variant(model, source, len(x), device, arm)
            variants[arm] = model.eval()
    baseline = variants["baseline"](e, u, x)
    for arm in ("frozen_freq", "layer_affine", "structure_dropout", "quadratic"):
        torch.testing.assert_close(variants[arm](e, u, x), baseline, atol=0, rtol=0)
    frozen = variants["frozen_freq"]
    frozen(e, u, x.detach()).square().sum().backward()
    for parameter in (*frozen.eig_encoder.freq_deltas_layers, *frozen.eig_encoder.freq_bias_layers):
        assert not parameter.requires_grad and parameter.grad is None
    assert frozen.alpha.weight.grad is not None
    affine = variants["affine_only"]
    affine(e, u, x.detach()).square().sum().backward()
    assert affine.alpha.weight.grad is None
    dropout = variants["structure_dropout"].feat_dp1.train()
    kept = dropout(torch.ones(16000, 28)).ne(0).float().mean(0)
    assert abs(float(kept[:6].mean()) - .70) < .015
    assert abs(float(kept[6:].mean()) - .85) < .015
    layered = variants["layer_affine"]
    with torch.no_grad():
        layered.layer_band_offset[0, 0].copy_(torch.linspace(.1, .5, 8))
    assert not torch.equal(layered(e, u, x), baseline)
    actual = variants["quadratic"]
    with torch.no_grad():
        actual.quadratic_gain.copy_(torch.linspace(-.5, .5, 8))
    dense = deepcopy(actual)
    x_dense = x.detach().clone().requires_grad_(True)
    observed = actual(e, u, x)
    expected = dense_forward(dense, eigenvalues, basis, x_dense)
    torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-4)
    upstream = torch.randn_like(observed)
    observed.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, x_dense.grad, atol=1e-6, rtol=1e-4)
    gradients = {}
    for (name, p), (_, q) in zip(actual.named_parameters(), dense.named_parameters()):
        if p.grad is None or q.grad is None:
            assert p.grad is None and q.grad is None, name
            continue
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
        gradients[name] = float((p.grad - q.grad).abs().max())
    print(json.dumps({"logits_max_error": float((observed - expected).abs().max().detach()),
                      "input_gradient_max_error": float((x.grad - x_dense.grad).abs().max()),
                      "parameter_gradient_max_error": max(gradients.values()),
                      "equal_initial_logits_arms": 4,
                      "frozen_affine_and_dropout_checks": "passed"}))


if __name__ == "__main__":
    main()
