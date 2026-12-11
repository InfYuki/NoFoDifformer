"""Evaluate label-free logit diffusion on a frozen default checkpoint using CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from large_graph_opt.round2.splits import development_indices, split_metadata
from large_graph_opt.round3.run import digest


PROTOCOL = "frozen_model_unlabeled_diffusion"
FORMULA = "Z + alpha * (P^k Z - Z); undirected uniform neighbor mean; isolated rows keep Z"
ARMS = {"roman-empire": "baseline", "ogbn-arxiv": "quadratic"}
GRID = [(k, a) for k in (1, 2) for a in (-.30, .20, .40)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def config_for(dataset, path):
    obj = read(path)
    check(obj.get("dataset") == dataset and type(obj.get("k")) is int
          and (obj["k"], obj.get("alpha")) in GRID, f"Invalid frozen configuration in {path}")
    return {key: obj[key] for key in ("dataset", "k", "alpha")}


def checked_indices(path, split, name, nodes):
    with np.load(path, allow_pickle=False) as archive:
        idx = archive[f"{name}_{split}"]
    check(idx.ndim == 1 and idx.dtype.kind in "iu" and len(idx) > 0 and idx.min() >= 0
          and idx.max() < nodes and len(np.unique(idx)) == len(idx), f"Invalid {name} partition")
    return idx


def filtered_logits(z, adjacency, grid):
    counts = np.diff(adjacency.indptr)
    denom = np.maximum(counts, 1).astype(np.float32)[:, None]
    isolated = counts == 0
    pooled = z
    for hop in range(1, max(k for k, _ in grid) + 1):
        pooled = (adjacency @ pooled) / denom
        pooled[isolated] = z[isolated]
        for k, alpha in grid:
            if k == hop:
                yield k, alpha, z + alpha * (pooled - z)


def metrics(logits, labels, index):
    import torch
    z = torch.from_numpy(logits[index])
    y = labels[index]
    correct = int((z.argmax(1) == y).sum())
    ce = torch.nn.functional.cross_entropy(z, y).item()
    check(math.isfinite(ce), "Nonfinite scoring loss")
    return dict(correct=correct, total=len(index), accuracy=correct/len(index), ce=ce)


def evaluate(args):
    import torch
    from large_graph_opt.features import degree_features, undirected_adjacency
    from large_graph_opt.round3.operators import install
    from scripts.train import build_training_model

    torch.set_num_threads(args.threads)
    phase = "official_validation" if args.official else "development"
    original = read(args.checkpoint.parent / (phase + ".json"))
    weight_hash = digest(args.checkpoint)
    check(weight_hash == original["checkpoint_sha256"], "Checkpoint and training record hash mismatch")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    check(all(original.get(key) == val for key, val in meta.items()), "Checkpoint metadata mismatch")
    ds, unit, seed = (meta[key] for key in ("dataset", "unit", "seed"))
    check(ds in ARMS and meta["arm"] == ARMS[ds] and meta["preset"] == "default", "Expected the default comparator")
    roman = ds == "roman-empire"
    split = unit if args.official and roman else 0
    check(meta["split"] == split, "Official split identity mismatch")
    if args.official:
        check(0 <= unit < (10 if roman else 3) and seed == 42 + unit, "Unregistered official unit or seed")
    else:
        check(seed in (42, 242) and 0 <= unit < (3 if roman else 2), "Unregistered development unit or seed")
    cfg = meta["model"]
    expected = dict(architecture="band_residual", optimization="original", nlayer=3, hidden_dim=128,
                    dim=16, nheads=2, k=3, num_layers=1, num_freq=8, Omega=50., delta_min=.25,
                    weight_penalty=.0001, tran_dropout=.4, feat_dropout=.45 if roman else .30,
                    prop_dropout=0., norm="layer")
    check(all(cfg.get(k) == v for k, v in expected.items()) and
          cfg.get("ffn_width", 128) == 128 and cfg.get("augment", "none") == "none" and
          cfg.get("ffn_activation", "gelu") == "gelu" and not meta.get("extra_features") and
          meta.get("basis_source", "official_cache") == "official_cache" and
          cfg.get("kv_dropout", .4) == .4 and cfg.get("readout_dropout", expected["feat_dropout"]) == expected["feat_dropout"] and
          not cfg.get("freq_no_decay", False) and original["training"]["lr"] == .005 and
          original["training"]["decay"] == .0005, "Unsupported weight configuration")
    config = config_for(ds, args.freeze_config) if args.freeze_config else None
    check(config is not None or (not args.official and seed == 42), "A single frozen configuration is required")
    grid = [(config["k"], config["alpha"])] if config else GRID
    identity = dict(protocol=PROTOCOL, formula=FORMULA, dataset=ds, arm=meta["arm"], preset="default",
                    unit=unit, seed=seed, split=split, checkpoint_sha256=weight_hash, config=config)
    if args.test:
        lock = read(args.lock)
        check(lock.get("protocol") == PROTOCOL and lock.get("formula") == FORMULA and
              lock.get("passed") is True and lock.get("config") == config and
              lock.get("config_sha256") == digest(args.freeze_config), "Invalid readout lock")
        rows = lock["checkpoints"]
        units = range(10 if roman else 3)
        check(sorted(r["unit"] for r in rows) == list(units) and all(r["seed"] == 42+r["unit"] for r in rows),
              "Incomplete official readout lock")
        for r in rows:
            cpu_report = args.lock.parent / r["validation_file"]
            check(digest(cpu_report) == r["validation_sha256"], "Locked validation file changed")
            v = read(cpu_report)
            check(v["protocol"] == PROTOCOL and v["phase"] == "official_validation" and
                  v["config"] == config and v["dataset"] == ds and all(v[key] == r[key] for key in
                  ("unit", "seed", "partitions", "checkpoint_sha256")) and len(v["candidates"]) == 1 and
                  v["candidates"][0]["correct"] == r["correct"] and v["baseline"]["correct"] == r["reference_correct"]
                  and v["candidates"][0]["total"] == v["baseline"]["total"] == r["total"],
                  "Lock counts or identities differ from signed official validation")
        gains = [100*(r["correct"]-r["reference_correct"])/r["total"] for r in rows]
        check(mean(gains) >= .20 and sum(d > 0 for d in gains) >= (7 if roman else 2),
              "Official readout gate failed")
        row = next(r for r in rows if r["unit"] == unit)
        valid_file = args.lock.parent / row["validation_file"]
        check(row["checkpoint_sha256"] == weight_hash and digest(valid_file) == row["validation_sha256"] and
              args.out.resolve() == (args.lock.parent / row["test_file"]).resolve(), "Locked artifacts do not match")
        old = read(valid_file)
        check(all(old.get(k) == v for k, v in identity.items()) and old["phase"] == "official_validation",
              "Locked CPU validation identity mismatch")

    folder = args.root / "nofo_cache" / ds
    cache = folder / "graph.pt"
    e, u, x, labels = torch.load(cache, map_location="cpu", weights_only=True)
    labels = labels.reshape(-1).long()
    nodes = len(x)
    check(len(labels) == nodes and e.ndim == 1 and u.shape == (nodes, len(e)), "Invalid official graph")
    check(hashlib.sha256(e.contiguous().numpy().data).hexdigest() == meta["spectral_sha256"],
          "Spectral points diverge from training")
    edges = args.edges or args.root / ("roman_empire.npz" if roman else "arxiv_edges.npz")
    check(digest(edges) == meta["edges_sha256"], "Edge archive diverges from training")
    with np.load(edges, allow_pickle=False) as archive:
        graph = undirected_adjacency(archive["edges"], nodes)
    splits = folder / "splits.npz"
    train = checked_indices(splits, split, "train", nodes)
    if args.official:
        val = checked_indices(splits, split, "valid", nodes)
        parts, fit, index = (train, val), train, val
        check(not np.intersect1d(train, val).size, "Overlapping official train and validation")
    else:
        parts = development_indices(ds, args.root, train, labels, unit)
        fit, _, index = parts
    partitions = split_metadata(parts)
    check(partitions == meta["partitions"], "Scoring partitions diverge from training")
    x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
    fit_x = x[fit]
    x = (x - fit_x.mean(0)) / fit_x.std(0).clamp_min(1e-6)
    del fit_x
    net = build_training_model(SimpleNamespace(**expected), 18 if roman else 40, x.shape[1], torch.device("cpu"))
    install(net, edges, nodes, "cpu", ARMS[ds])
    net.load_state_dict(ckpt["weights"], strict=True)
    with torch.inference_mode():
        z = net.eval()(e, u, x).contiguous().numpy()
    check(np.isfinite(z).all(), "Nonfinite baseline logits")

    def score_all(idx):
        return (metrics(z, labels, idx), [dict(k=k, alpha=a, **metrics(matrix, labels, idx))
                                         for k, a, matrix in filtered_logits(z, graph, grid)])

    baseline, candidates = score_all(index)
    source = {key: original["score"][key] for key in ("correct", "total", "ce")}
    check(source["total"] == baseline["total"], "Stored and CPU validation denominators differ")
    result = dict(identity, phase=phase, partitions=partitions, graph_sha256=digest(cache),
                  edges_sha256=meta["edges_sha256"], source=source, baseline=baseline, candidates=candidates,
                  cpu_source_delta_correct=baseline["correct"]-source["correct"],
                  cpu_threads=args.threads, torch_version=str(torch.__version__))
    if args.test:
        check(old["partitions"] == partitions and old["graph_sha256"] == result["graph_sha256"] and
              old["edges_sha256"] == result["edges_sha256"] and old["baseline"] == baseline and
              old["candidates"] == candidates and row["reference_correct"] == baseline["correct"] and
              row["correct"] == candidates[0]["correct"] and row["total"] == baseline["total"],
              "CPU official validation replay differs from the signed results")
        # The test indices are opened only after exact CPU validation reproduction.
        test_idx = checked_indices(splits, split, "test", nodes)
        check(len(train)+len(val)+len(test_idx) == nodes and
              len(np.unique(np.concatenate((train, val, test_idx)))) == nodes, "Invalid official test partition")
        base, contrast = score_all(test_idx)
        result.update(phase="test", validation_sha256=digest(valid_file), lock_sha256=digest(args.lock),
                      test=dict(baseline=base, candidates=contrast,
                                indices_sha256=hashlib.sha256(np.asarray(test_idx, dtype="<i8").data).hexdigest()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--freeze-config", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.official and not args.freeze_config:
        parser.error("Use positive --threads and provide --freeze-config for official units")
    if bool(args.lock) != args.test or args.test and not args.official:
        parser.error("Locked test requires --official --test --lock")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    with partial.open("x", encoding="utf-8") as file:
        try:
            if args.out.exists():
                raise FileExistsError(args.out)
            json.dump(evaluate(args), file, indent=2, allow_nan=False)
        except BaseException:
            file.close()
            partial.unlink()
            raise
    partial.replace(args.out)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
