"""Measure low32 and mixed32 projections on identical, frozen low32 layer inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from large_graph_opt.features import degree_features, undirected_adjacency
from large_graph_opt.round2.splits import development_indices, split_metadata
from large_graph_opt.round3.operators import install, shared_response
from large_graph_opt.round3.run import digest, save_json


def ratio(a, b):
    return float(a / b) if b else None


def extent(values):
    lo, hi = float(values.min()), float(values.max())
    return dict(min=lo, max=hi, span=hi - lo)


def measure(hidden, basis, gain):
    """Use orthonormal spectral coordinates; accumulate in float64 by channel."""
    rank = basis.shape[1]
    energy = basis.new_zeros(rank)
    centered_energy = basis.new_zeros(rank)
    hidden_total = centered_total = 0.
    output_min, output_max = float("inf"), -float("inf")
    basis_sums = basis.sum(0)[:, None]
    for channels in hidden.split(16, dim=1):
        h = channels.double()
        c = basis.T @ h
        mean = h.mean(0)
        centered_energy += (c - basis_sums * mean).square().sum(1)
        centered_total += (h - mean).square().sum().item()
        energy += c.square().sum(1)
        hidden_total += h.square().sum().item()
        projected = basis @ (gain[:, None] * c)
        output_min = min(output_min, projected.min().item())
        output_max = max(output_max, projected.max().item())
    filtered = gain.square() * energy
    retained, filtered_total = energy.sum().item(), filtered.sum().item()
    halves = {}
    for name, slc in (("first16", slice(0, 16)), ("last16", slice(16, 32))):
        halves[name] = dict(
            retained_fraction=ratio(energy[slc].sum().item(), retained),
            filtered_fraction=ratio(filtered[slc].sum().item(), filtered_total),
            gain=extent(gain[slc]),
        )
    return dict(hidden_energy=hidden_total, retained_fraction=ratio(retained, hidden_total),
                centered_retained_fraction=ratio(centered_energy.sum().item(), centered_total),
                filtered_energy_over_hidden=ratio(filtered_total, hidden_total),
                filtered_node_values=dict(min=output_min, max=output_max, span=output_max-output_min),
                halves=halves, projected_energy_per_mode=energy.tolist(),
                filtered_energy_per_mode=filtered.tolist())


def tensor_hash(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().data).hexdigest()


def check_lock(path, checksum):
    lock = json.loads(path.read_text())
    entries = lock.get("checkpoints", lock.get("runs", ()))
    if not any(row.get("checkpoint_sha256", row.get("sha256")) == checksum for row in entries):
        raise ValueError(f"Checkpoint absent from {path}")


@torch.inference_mode()
def run(args):
    from scripts.official_data import load_official_data, official_split_id
    from scripts.train import build_training_model

    torch.set_num_threads(args.threads)
    checksum = digest(args.checkpoint)
    if args.lock is not None:
        check_lock(args.lock, checksum)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    m = state.get("metadata", state)
    dataset, config = m["dataset"], m["model"]
    arm = m.get("arm", "baseline")
    if (arm not in ("baseline", "quadratic") or m.get("preset", "default") != "default"
            or config.get("augment", "none") != "none" or m.get("extra_features") is not None
            or m.get("basis_source", "official_cache") != "official_cache"
            or any(m.get(key) for key in ("hops", "completion", "independent"))):
        raise ValueError("Expected a low32 full-band baseline or quadratic reference")
    roman = dataset == "roman-empire"
    if dataset not in ("ogbn-arxiv", "roman-empire"):
        raise ValueError(dataset)
    raw = args.root / ("roman_empire.npz" if roman else "arxiv_edges.npz")
    cache = args.root / "nofo_cache"
    mixed_path = args.root / "round4_basis" / dataset / "mixed.npz"
    raw_hash = digest(raw)
    basis_record = json.loads(mixed_path.with_name("diagnostics.json").read_text())
    if (basis_record["mixed_sha256"] != digest(mixed_path) or basis_record["dataset"] != dataset
            or basis_record["edges_sha256"] != raw_hash or m.get("edges_sha256", raw_hash) != raw_hash
            or basis_record["graph_cache_sha256"] != digest(cache / dataset / "graph.pt")):
        raise ValueError("Graph, mixed basis, diagnostics or checkpoint fingerprints do not agree")
    (e, u, x, labels), ids = load_official_data(dataset, cache, official_split_id(dataset, m["split"], 0))
    partitions = m.get("partitions", {})
    if "dev" in partitions:
        ids = development_indices(dataset, args.root, ids[0], labels, m["unit"])
    checked_parts = split_metadata(ids if "dev" in partitions else ids[:2])
    if partitions and partitions != checked_parts:
        raise ValueError("Fitting or selection nodes differ from those of the checkpoint")
    with np.load(mixed_path, allow_pickle=False) as data:
        mixed_e, mixed_u = torch.from_numpy(data["e"]), torch.from_numpy(data["u"])
    if (e.shape != (32,) or mixed_e.shape != e.shape or u.shape != (len(x), 32)
            or mixed_u.shape != u.shape or not torch.equal(e[:16], mixed_e[:16])
            or not torch.equal(u[:, :16], mixed_u[:, :16])
            or m.get("spectral_sha256", tensor_hash(e)) != tensor_hash(e)
            or m.get("basis_vectors_sha256", tensor_hash(u)) != tensor_hash(u)):
        raise ValueError("Expected aligned rank-32 bases with the checkpoint's original low modes")
    if m.get("structural", True):
        with np.load(raw) as data:
            graph = undirected_adjacency(data["edges"], len(x))
        x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
        del graph
    if m.get("standardize", True):
        fitting = x[torch.as_tensor(ids[0])]
        x = (x - fitting.mean(0)) / fitting.std(0).clamp_min(1e-6)
        del fitting
    net = build_training_model(SimpleNamespace(**config), 18 if roman else 40, x.shape[1], torch.device("cpu"))
    if "metadata" in state:
        install(net, raw, len(x), "cpu", arm)
    else:
        from roman_diagnostics.run import install_full_band
        install_full_band(net, raw, len(x), "cpu")
    net.load_state_dict(state["weights"])
    net.eval()
    bases = {"low32": (e, u.double()), "mixed32": (mixed_e, mixed_u.double())}
    gains = {name: shared_response(net, points, arm).reshape(32).double()
             for name, (points, _) in bases.items()}
    layers = []

    # transformer_encoder receives the exact h used for propagate(h) and U.T @ h.
    # Its first operation is mha_norm(h), allowing a read-only module hook.
    def capture(_module, inputs):
        (hidden,) = inputs
        layers.append(dict(layer=len(layers), **{
            name: measure(hidden, vectors, gains[name]) for name, (_, vectors) in bases.items()
        }))

    handle = net.mha_norm.register_forward_pre_hook(capture)
    try:
        logits = net(e, u, x)
    finally:
        handle.remove()
    if len(layers) != net.nlayer or not logits.isfinite().all():
        raise ValueError("Incomplete layer hooks or nonfinite model output")
    valid = torch.as_tensor(ids[1])
    return dict(dataset=dataset, arm=arm, split=m["split"], unit=m.get("unit"), seed=m["seed"],
                checkpoint_sha256=checksum, lock_sha256=digest(args.lock) if args.lock else None,
                graph_cache_sha256=basis_record["graph_cache_sha256"], edges_sha256=raw_hash,
                mixed_sha256=basis_record["mixed_sha256"], fitted_partitions=checked_parts,
                checkpoint_epoch=state["epoch"], selection_nodes=len(valid),
                selection_correct=int((logits[valid].argmax(1) == labels[valid]).sum()),
                trajectory="frozen checkpoint, CPU eval, original low32 forward; both measurements use identical h",
                fractions="retained = ||U.T h||²/||h||²; filtered energy uses gain² per mode; halves divide their corresponding projected totals",
                mode_order="low32 halves: lowest 1-16, 17-32; mixed32 halves: lowest 16, highest 16, both ascending",
                spectra={name: dict(eigenvalues=points.tolist(), gain=gains[name].tolist(),
                                    gain_range=extent(gains[name])) for name, (points, _) in bases.items()},
                layers=layers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--lock", type=Path, help="Verify membership in a round-1, round-3 or round-4 lock")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, result)
    print(json.dumps({"file": str(args.out), "fraction": [
        [layer[key]["retained_fraction"] for key in ("low32", "mixed32")] for layer in result["layers"]]}))


if __name__ == "__main__":
    main()
