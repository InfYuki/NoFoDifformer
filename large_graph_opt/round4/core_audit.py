"""Audit locked round-four models on official validation nodes with a frozen readout mask."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from large_graph_opt.features import degree_features, undirected_adjacency
from large_graph_opt.round2.splits import split_metadata
from large_graph_opt.round3.operators import install
from large_graph_opt.round3.run import digest, save_json
from large_graph_opt.round4.coverage import tensor_hash
from large_graph_opt.round4.run import augment_model, prepare_inputs
from large_graph_opt.round4.study import IDENTITY, NEW, OLD


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keyed(row):
    return tuple(row[k] for k in ("dataset", "variant", "source", "unit", "seed"))


def locked_jobs(work, all_units):
    lock = json.loads((work / "combined-lock.json").read_text())
    jobs = json.loads((work / "combined_replay.json").read_text())
    records = {keyed(r): r for r in lock["checkpoints"]}
    require(len(records) == len(lock["checkpoints"]) == len(jobs)
            and set(records) == {keyed(j) for j in jobs}, "Replay manifest and lock differ")
    for rel, sig in lock["cached_data_sha256"].items():
        require(digest(work / "data" / rel) == sig, f"Changed locked cache: {rel}")
    selected = []
    seen = set()
    for j in sorted(jobs, key=lambda row: (row["dataset"], row["variant"], row["unit"], row["seed"])):
        record = records[keyed(j)]
        require(j["arm"] == record["arm"] and j["preset"] == record["preset"]
                and "--official" in j["args"] and j["module"] in (NEW, OLD), f"Invalid official job: {j}")
        group = j["dataset"], j["variant"]
        if all_units or group not in seen:
            selected.append((j, record))
        seen.add(group)
    return selected


def inputs(work, job, meta):
    from scripts.official_data import official_split_id

    dataset = job["dataset"]
    roman = dataset == "roman-empire"
    split = official_split_id(dataset, job["unit"] if roman else 0, 0)
    require(split == meta["split"], "Incorrect official split")
    base = work / "data" / "nofo_cache" / dataset
    e, u, x, labels = torch.load(base / "graph.pt", map_location="cpu", weights_only=True)
    with np.load(base / "splits.npz") as archive:
        fit, valid = (archive[f"{name}_{split}"] for name in ("train", "valid"))
    require(split_metadata((fit, valid)) == meta["partitions"], "Changed fitting or validation nodes")
    # Read only input attachment paths from the manifest. Model dimensions, activation
    # and optimization settings are bound by the checkpoint metadata in the lock.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--basis", type=Path)
    parser.add_argument("--extra-features", type=Path)
    args, _ = parser.parse_known_args(job["args"])
    for key, path in vars(args).items():
        if path is not None:
            setattr(args, key, work / path)
    e, u, x, extra = prepare_inputs(args, e, u, x)
    require(tensor_hash(e) == meta["spectral_sha256"], "Eigenvalue fingerprint differs")
    if job["module"] == NEW:
        require(all(meta[k] == v for k, v in extra.items()), "External input fingerprints differ")
    else:
        require(args.basis is None and args.extra_features is None, "Unexpected legacy input flags")
    edges = work / "data" / ("roman_empire.npz" if roman else "arxiv_edges.npz")
    require(digest(edges) == meta["edges_sha256"], "Edge fingerprint differs")
    with np.load(edges) as archive:
        graph = undirected_adjacency(archive["edges"], len(x))
    x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
    fitting = x[torch.as_tensor(fit)]
    x = (x - fitting.mean(0)) / fitting.std(0).clamp_min(1e-6)
    return edges, e, u, x, torch.as_tensor(valid), labels.reshape(-1)[valid]


def build(state, edges, x):
    from models.model_DTGFKAN import FeedForwardNetwork
    from scripts.train import build_training_model

    meta = state["metadata"]
    cfg = meta["model"]
    classes = 18 if meta["dataset"] == "roman-empire" else 40
    net = build_training_model(SimpleNamespace(**cfg), classes, x.shape[1], torch.device("cpu"))
    old = net.ffn
    width = cfg.get("ffn_width", 256 if meta["preset"] == "ffn256" else old.layer1.out_features)
    if width != old.layer1.out_features:
        net.ffn = FeedForwardNetwork(old.layer1.in_features, width, old.layer2.out_features)
    if cfg.get("ffn_activation", "gelu") == "silu":
        net.ffn.gelu = torch.nn.SiLU()
    readout_p = net.feat_dp2.p * (.5 if meta["preset"] in ("readout_half", "head_half") else 1.)
    net.feat_dp2.p = cfg.get("readout_dropout", readout_p)
    kv_p = .20 if meta["preset"] == "kv20" else net.mha.att_dropout.p
    net.mha.att_dropout.p = cfg.get("kv_dropout", kv_p)
    require(meta["arm"] in ("baseline", "quadratic"), f"Unexpected locked arm: {meta['arm']}")
    install(net, edges, len(x), "cpu", meta["arm"])
    augment_model(net, SimpleNamespace(augment=cfg.get("augment", "none")))
    net.load_state_dict(state["weights"], strict=True)
    require(sum(p.numel() for p in net.parameters() if p.requires_grad) == meta["parameters"],
            "Trainable parameter count differs from checkpoint metadata")
    return net.eval()


def forwards(net, e, u, x, valid):
    """Read gate inputs and scores from the unmodified forward, then zero only alpha's output."""
    seen = {}
    layers = []

    def gain_hook(_, __, response):
        seen["gain"] = response

    def gate_inputs(_, args):
        # The original transformer concatenates [h, attention(h), spectral(h)] here.
        h, _, spectral = args[0].chunk(3, dim=1)
        seen["projection"] = (u[valid] @ (seen["gain"] * (u.T @ h)))
        seen["spectral"] = spectral[valid]

    def gate_output(_, __, logits):
        weight = logits[valid].softmax(dim=-1)[:, 2:3]
        shared = seen.pop("projection")
        spectral = seen.pop("spectral")
        layers.append(dict(layer=len(layers), gate_mean=weight.mean().item(),
                           shared_l2=shared.norm().item(), gated_shared_l2=(weight * shared).norm().item(),
                           gated_total_spectral_l2=(weight * spectral).norm().item()))

    hooks = [net.alpha.register_forward_hook(gain_hook),
             net.gate_norm.register_forward_pre_hook(gate_inputs),
             net.gate_linear.register_forward_hook(gate_output)]
    try:
        original = net(e, u, x)[valid]
    finally:
        for handle in hooks:
            handle.remove()
    require(len(layers) == net.nlayer, "Incomplete gate observations")
    masked_calls = []

    def zero_shared(_, __, output):
        masked_calls.append(tuple(output.shape))
        return torch.zeros_like(output)

    handle = net.alpha.register_forward_hook(zero_shared)
    try:
        masked = net(e, u, x)[valid]
    finally:
        handle.remove()
    require(masked_calls == [tuple(seen["gain"].shape)], "Unexpected number of masked readouts")
    require(torch.isfinite(original).all() and torch.isfinite(masked).all(), "Nonfinite logits")
    return original, masked, layers, seen["gain"]


@torch.inference_mode()
def audit(work, job, lock):
    folder = work / "results" / job["source"] / job["name"]
    path = folder / "checkpoint.pt"
    require(digest(path) == lock["checkpoint_sha256"], f"Changed checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    report = json.loads((folder / "official_validation.json").read_text())
    for key in (*IDENTITY, "model", "parameters", "partitions", "edges_sha256", "spectral_sha256"):
        require(meta[key] == lock[key] == report[key], f"Mismatch for {key} in {path}")
    require(state["epoch"] == lock["best_epoch"] and report["checkpoint_sha256"] == lock["checkpoint_sha256"]
            and report["score"]["correct"] == lock["official_validation"], "Validation record differs from lock")
    edges, e, u, x, valid, y = inputs(work, job, meta)
    n = len(valid)
    require(n == report["score"]["total"], "Validation denominator differs")
    net = build(state, edges, x)
    with torch.no_grad():
        original, masked, layers, gain = forwards(net, e, u, x, valid)
    orig, mask = original.argmax(1), masked.argmax(1)
    correct, masked_correct = int((orig == y).sum()), int((mask == y).sum())
    mapped = [net.eig_encoder._construct_freqs(i) for i in range(net.eig_encoder.num_layers)]
    frequency = [dict(min=f.min().item(), max=f.max().item(), values=f.tolist()) for f in mapped]
    return dict(**{k: job[k] for k in ("name", "dataset", "variant", "arm", "preset", "unit", "seed", "source")},
                checkpoint_sha256=lock["checkpoint_sha256"], model=meta["model"], valid_nodes=n,
                npu_correct=lock["official_validation"], cpu_correct=correct,
                cpu_minus_npu_correct=correct - lock["official_validation"],
                masked_cpu_correct=masked_correct, masked_minus_full_correct=masked_correct-correct,
                masked_minus_full_pp=100*(masked_correct-correct)/n,
                changed_predictions=int((orig != mask).sum()), correct_to_wrong=int(((orig == y) & (mask != y)).sum()),
                wrong_to_correct=int(((orig != y) & (mask == y)).sum()),
                max_logit_change=(original-masked).abs().max().item(),
                mapped_frequencies=frequency, gain_min=gain.min().item(), gain_max=gain.max().item(), layers=layers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("core-audit.json"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--all", action="store_true", help="Audit each locked split and seed")
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    jobs = locked_jobs(args.work, args.all)
    results = []
    for job, record in jobs:
        row = audit(args.work, job, record)
        results.append(row)
        print(json.dumps({k: row[k] for k in ("name", "cpu_minus_npu_correct", "masked_minus_full_pp")}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, dict(lock_sha256=digest(args.work / "combined-lock.json"),
                             replay_manifest_sha256=digest(args.work / "combined_replay.json"),
                             units="all" if args.all else "first locked unit per dataset and variant",
                             intervention="zero entire shared nonharmonic readout output during frozen inference",
                             layer_norms="official validation rows; original forward, nodewise spectral gate softmax",
                             purpose="post-selection diagnostic", results=results))


if __name__ == "__main__":
    main()
