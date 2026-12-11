"""Run with python -m large_graph_opt.round3.verify from the source root."""

from copy import deepcopy
from io import BytesIO
import math

import numpy as np
import torch
from torch.nn import functional as F

from large_graph_opt.round3.operators import ARMS, GATED, QUADRATIC, SCALED, install
from models.nofo_multiscale import MultiScaleGrokFormer


def make_model(original, edges, nodes, arm):
    source = BytesIO()
    np.savez(source, edges=edges)
    source.seek(0)
    model = deepcopy(original)
    install(model, source, nodes, "cpu", arm)
    return model


def dense_adjacency(edges, nodes):
    adjacency = torch.zeros(nodes, nodes)
    for source, target in edges:
        if source != target:
            adjacency[source, target] = adjacency[target, source] = 1
    inverse = adjacency.sum(1).clamp_min(1).rsqrt()
    return inverse[:, None] * adjacency * inverse[None, :]


def dense_response(model, e, arm):
    if arm == "s0":
        return model.constant_response.expand_as(e)
    points = e
    if arm in SCALED:
        span = e.max() - e.min()
        points = (e - e.min()) / span if span > 0 else torch.zeros_like(e)
    encoder = model.eig_encoder
    raw = (F.softplus(encoder.freq_deltas_layers[0]) + encoder.delta_min).cumsum(0)
    raw = raw + encoder.freq_bias_layers[0]
    frequencies = encoder.Omega * torch.tanh(raw / encoder.Omega)
    channels = []
    for order, readout in enumerate(encoder.readouts_layers[0], start=1):
        phase = torch.outer(points**order, frequencies)
        basis = torch.cat((torch.ones_like(e[:, None]), phase.sin() / math.sqrt(encoder.num_freq),
                           phase.cos() / math.sqrt(encoder.num_freq)), dim=1)
        channels.append(readout(basis))
    return model.alpha(torch.cat(channels, dim=1)).flatten()


def dense_forward(model, e, u, x, adjacency, arm):
    identity = torch.eye(len(x))
    squared = adjacency @ adjacency
    returning = torch.diag(squared.diag())
    residual = {
        "quadratic": identity - squared,
        "identity": identity,
        "nonreturn": squared - returning,
        "return_only": returning,
    }
    if arm in GATED:
        structure = x[:, -22:]
        if arm == "gated_shuffled":
            structure = structure[model.gate_permutation]
        gate = model.gate_bias
        if arm != "gated_const":
            gate = gate + (structure @ model.gate_weight).flatten()
        gate = torch.diag(gate.expand(len(x))) @ (adjacency - identity)
    shared = u @ torch.diag(dense_response(model, e, arm)) @ u.T
    lo, hi = model.band_coeff
    laplacian = identity - adjacency
    hidden = model.linear_encoder(x)
    depth = model.depth_logits.softmax(0)
    output = depth[0] * hidden
    for layer in range(model.nlayer):
        spectral = hidden * lo + (laplacian @ hidden) * ((hi - lo) / 2) + shared @ hidden
        if arm in QUADRATIC:
            spectral = spectral + (residual[arm] @ hidden) * model.quadratic_gain
        if arm in GATED:
            spectral = spectral + gate @ hidden
        hidden = model.transformer_encoder(hidden, spectral, layer)
        output = output + depth[layer + 1] * hidden
    return model.classify(output)


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=4e-6)


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(153)
    original = MultiScaleGrokFormer(
        3, 28, arm="band_residual", nlayer=3, hidden_dim=8, dim=16,
        nheads=2, k=3, num_layers=1, num_freq=8, norm="layer",
    ).eval()
    edges = np.array([(0, 1), (0, 1), (1, 0), (1, 2), (2, 3), (3, 0), (3, 4), (2, 2)])
    inputs = torch.randn(6, 28)
    adjacency = dense_adjacency(edges, len(inputs))
    points, basis = torch.linalg.eigh(torch.eye(len(inputs)) - adjacency)
    e, u = points[:3], basis[:, :3]
    baseline = make_model(original, edges, len(inputs), "baseline")(e, u, inputs).detach()
    permutation = torch.tensor([5, 1, 3, 4, 0, 2])
    inverse = permutation.argsort()
    probe = torch.randn_like(baseline)
    for arm in ARMS:
        actual = make_model(original, edges, len(inputs), arm)
        with torch.no_grad():
            initial = actual(e, u, inputs)
            if arm in QUADRATIC + GATED + ("s1",):
                torch.testing.assert_close(initial, baseline, rtol=0, atol=0)
            if arm == "s0":
                compare(actual.constant_response, dense_response(original, e, "baseline").mean())
            if arm in QUADRATIC:
                actual.quadratic_gain.copy_(torch.linspace(-.4, .7, actual.hidden_dim))
            if arm in GATED:
                actual.gate_bias.fill_(.17)
                if arm != "gated_const":
                    actual.gate_weight[:, 0].copy_(torch.linspace(-.2, .2, 22))
            if arm == "s3_grid":
                encoder = actual.eig_encoder
                expected = torch.arange(1, encoder.num_freq + 1) * (math.log(2) + encoder.delta_min)
                compare(encoder._construct_freqs(0), encoder.Omega * (expected / encoder.Omega).tanh())
            if arm in SCALED:
                flat = torch.full_like(e, .002)
                compare(actual(flat, u, inputs), dense_forward(actual, flat, u, inputs, adjacency, arm))
        expected = make_model(original, edges, len(inputs), arm)
        expected.load_state_dict(actual.state_dict())
        sparse_input = inputs.clone().requires_grad_()
        dense_input = inputs.clone().requires_grad_()
        sparse_logits = actual(e, u, sparse_input)
        dense_logits = dense_forward(expected, e, u, dense_input, adjacency, arm)
        compare(sparse_logits, dense_logits)
        (sparse_logits * probe).sum().backward()
        (dense_logits * probe).sum().backward()
        compare(sparse_input.grad, dense_input.grad)
        for (name, parameter), (_, reference) in zip(actual.named_parameters(), expected.named_parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=5e-4, atol=4e-6,
                                       msg=lambda message: f"{arm} {name}\n{message}")
        if arm in {"s1", "s2", "s3_grid"}:
            assert all(not p.requires_grad for p in actual.eig_encoder.freq_deltas_layers)
            assert all(not p.requires_grad for p in actual.eig_encoder.freq_bias_layers)
        renamed = make_model(original, inverse.numpy()[edges], len(inputs), arm)
        renamed.load_state_dict(actual.state_dict())
        if arm == "gated_shuffled":
            renamed.gate_permutation.copy_(inverse[actual.gate_permutation[permutation]])
        with torch.no_grad():
            compare(renamed(e, u[permutation], inputs[permutation]), sparse_logits[permutation])
        print(f"{arm}: dense forward, gradients, and permutation passed")


if __name__ == "__main__":
    main()
