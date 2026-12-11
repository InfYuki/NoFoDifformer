"""Independent ogbn-arxiv CPU readout with residual anchors from fitting labels."""

import argparse
from collections import namedtuple
from functools import lru_cache
import hashlib
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from large_graph_opt.features import degree_features, undirected_adjacency
from large_graph_opt.round2.splits import development_indices, split_metadata
from large_graph_opt.round4.core_audit import build
from large_graph_opt.round4.diffuse import check, checked_indices, digest, read
from large_graph_opt.round4.diffuse_study import save, weight


DATASET = "ogbn-arxiv"
PROTOCOL = "round5_fit_label_residual_anchor"
GRID = [(k, b) for k in (1, 2) for b in (.10, .30, .50)]
PERM_SEED = 20261210
Replay = namedtuple("Replay", "base candidate labels fit valid")


@lru_cache(maxsize=32)
def data_hash(path, size, modified):
    return digest(path)


def fingerprint(path):
    stat = path.stat()
    return data_hash(path, stat.st_size, stat.st_mtime_ns)


def corrections(graph, prob, fit, source_labels, hops):
    """Inputs contain only source labels aligned to fit. Empty neighborhoods get zero."""
    fit = np.asarray(fit)
    source_labels = np.asarray(source_labels)
    check(source_labels.shape == fit.shape and source_labels.dtype.kind in "iu"
          and 0 <= source_labels.min() and source_labels.max() < prob.shape[1], "Invalid fitting labels")
    # Propagating numerator and mask together gives both exactly the same walk.
    pool = np.zeros((len(prob), prob.shape[1] + 1), dtype=np.float32)
    pool[fit, :-1] = -prob[fit]
    pool[fit, source_labels] += 1
    pool[fit, -1] = 1
    degree = np.maximum(np.diff(graph.indptr), 1).astype(np.float32)[:, None]
    for k in range(1, max(hops) + 1):
        pool = (graph @ pool) / degree
        if k in hops:
            mass = pool[:, -1:]
            corrected = np.zeros_like(pool[:, :-1])
            np.divide(pool[:, :-1], mass, out=corrected, where=mass > 0)
            yield k, corrected, mass[:, 0]


def evaluated(graph, prob, fit, labels_fit, grid, index, target, baseline):
    rows, predictions = [], {}
    for k, residual, mass in corrections(graph, prob, fit, labels_fit, {k for k, _ in grid}):
        for hop, beta in grid:
            if k != hop:
                continue
            pred = (prob + beta * residual).argmax(1)
            correct = int(np.count_nonzero(pred[index] == target))
            rows.append(dict(k=k, beta=beta, correct=correct, covered=int(np.count_nonzero(mass[index])),
                             delta_pp=100 * (correct - baseline) / len(index)))
            if len(grid) == 1:
                predictions[(k, beta)] = pred
    return rows, predictions


@torch.inference_mode()
def unit(root, u, seed, official, grid):
    data = root / "data"
    folder = data / "nofo_cache" / DATASET
    path = weight(root, DATASET, u, seed, official)
    record_path = path.parent / ("official_validation.json" if official else "development.json")
    record = read(record_path)
    signature = digest(path)
    check(signature == record["checkpoint_sha256"], "Checkpoint checksum differs from training")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    check(all(record.get(k) == v for k, v in meta.items()), "Checkpoint metadata differs from training")
    check((meta["dataset"], meta["arm"], meta["preset"], meta["unit"], meta["seed"], meta["split"])
          == (DATASET, "quadratic", "default", u, seed, 0) and not meta.get("extra_features")
          and meta.get("basis_source", "official_cache") == "official_cache"
          and meta["model"].get("augment", "none") == "none", "Expected the unmodified quadratic reference")
    e, v, x, labels = torch.load(folder / "graph.pt", map_location="cpu", weights_only=True)
    labels = labels.reshape(-1).numpy()
    check(hashlib.sha256(e.contiguous().numpy().data).hexdigest() == meta["spectral_sha256"],
          "Spectral points differ from training")
    edge_path = data / "arxiv_edges.npz"
    check(fingerprint(edge_path) == meta["edges_sha256"], "Edge list differs from training")
    with np.load(edge_path, allow_pickle=False) as raw:
        graph = undirected_adjacency(raw["edges"], len(x))
    splits = folder / "splits.npz"
    train = checked_indices(splits, 0, "train", len(x))
    if official:
        parts = train, checked_indices(splits, 0, "valid", len(x))
    else:
        # arxiv windows depend only on publication year; the shared split validator
        # receives constant placeholders so even its coverage check cannot read targets.
        parts = development_indices(DATASET, data, train, np.zeros(len(x), dtype=np.int8), u)
    fit, index = parts[0], parts[-1]
    partitions = split_metadata(parts)
    check(partitions == meta["partitions"] and not np.intersect1d(fit, index).size,
          "Invalid or altered fitting and evaluation partitions")
    x = torch.cat((x, torch.from_numpy(degree_features(graph))), dim=1)
    fit_x = x[fit]
    x = (x - fit_x.mean(0)) / fit_x.std(0).clamp_min(1e-6)
    del fit_x
    net = build(state, edge_path, x)
    z = net(e, v, x)
    check(torch.isfinite(z).all(), "Nonfinite frozen-model outputs")
    base = z.argmax(1).numpy()
    prob = z.softmax(1).numpy()
    source = labels[fit]
    target = labels[index]
    correct = int(np.count_nonzero(base[index] == target))
    check(len(index) == record["score"]["total"], "Invalid archived scoring denominator")
    rows, preds = evaluated(graph, prob, fit, source, grid, index, target, correct)
    result = dict(unit=u, seed=seed, checkpoint_sha256=signature, training_record_sha256=digest(record_path),
                  graph_sha256=fingerprint(folder / "graph.pt"), edges_sha256=meta["edges_sha256"],
                  partitions=partitions, fit_nodes=len(fit), total=len(index), reference_correct=correct,
                  npu_reference_correct=record["score"]["correct"], candidates=rows)
    if not official:
        shuffled = np.random.default_rng(PERM_SEED).permutation(source)
        result["permuted"], _ = evaluated(graph, prob, fit, shuffled, grid, index, target, correct)
    replay = Replay(base, preds[grid[0]], labels, fit, index) if official else None
    return result, replay


def paired(rows, config, key="candidates"):
    pairs = []
    for row in rows:
        candidate, = [c for c in row[key] if (c["k"], c["beta"]) == config]
        pairs.append(dict(unit=row["unit"], seed=row["seed"], total=row["total"],
                          reference_correct=row["reference_correct"], correct=candidate["correct"],
                          delta_pp=100*(candidate["correct"]-row["reference_correct"])/row["total"]))
    gains = [p["delta_pp"] for p in pairs]
    return dict(k=config[0], beta=config[1], pairs=pairs, mean_pp=mean(gains),
                paired_sd_pp=stdev(gains), positive=sum(g > 0 for g in gains),
                accuracy_pct=mean(100*p["correct"]/p["total"] for p in pairs),
                reference_pct=mean(100*p["reference_correct"]/p["total"] for p in pairs))


def development(root, out):
    screen = [unit(root, u, 42, False, GRID)[0] for u in range(2)]
    cfg = max(GRID, key=lambda c: paired(screen, c)["mean_pp"])
    confirm = [unit(root, u, 242, False, [cfg])[0] for u in range(2)]
    check(all(all(a[k] == b[k] for k in ("partitions", "graph_sha256", "edges_sha256"))
              for a, b in zip(screen, confirm)), "Development windows do not match across seeds")
    r42, r242 = paired(screen, cfg), paired(confirm, cfg)
    combined = mean((r42["mean_pp"], r242["mean_pp"]))
    result = dict(protocol=PROTOCOL, selected=dict(k=cfg[0], beta=cfg[1]), screen=screen, confirm=confirm,
                  grid_metrics=[paired(screen, c) for c in GRID], seed42=r42, seed242=r242,
                  combined_mean_pp=combined, passed=r42["mean_pp"] > 0 and r242["mean_pp"] > 0 and combined >= .20,
                  permutation_seed=PERM_SEED, permuted_seed42=paired(screen, cfg, "permuted"),
                  permuted_seed242=paired(confirm, cfg, "permuted"))
    save(out / "dev.json", result)
    return result


def signed_lock(out, cfg, rows, met):
    return dict(protocol=PROTOCOL, selected=dict(k=cfg[0], beta=cfg[1]), passed=True,
                development_sha256=digest(out / "dev.json"), official_sha256=digest(out / "official.json"),
                checkpoints=[dict(**{k: row[k] for k in ("unit", "seed", "checkpoint_sha256", "training_record_sha256",
                                                          "partitions", "graph_sha256", "edges_sha256")},
                                  total=p["total"], reference_correct=p["reference_correct"], correct=p["correct"])
                             for row, p in zip(rows, met["pairs"])])


def official_or_test(root, out, test):
    dev = read(out / "dev.json")
    check(dev["protocol"] == PROTOCOL, "Unknown development protocol")
    cfg = dev["selected"]["k"], dev["selected"]["beta"]
    check(cfg in GRID and cfg == max(GRID, key=lambda c: paired(dev["screen"], c)["mean_pp"]),
          "The selected configuration differs from the registered development rule")
    a, b = paired(dev["screen"], cfg), paired(dev["confirm"], cfg)
    dev_ok = min(a["mean_pp"], b["mean_pp"]) > 0 and mean((a["mean_pp"], b["mean_pp"])) >= .20
    check(dev_ok == dev["passed"], "Development gate disagrees with paired scores")
    if not dev_ok:
        return dict(passed=False, stopped="development")
    if test:
        original = read(out / "official.json")
        check(original["protocol"] == PROTOCOL and original["selected"] == dev["selected"]
              and original["development_sha256"] == digest(out / "dev.json"), "Official evidence differs")
        rows = original["rows"]
        met = paired(rows, cfg)
        official_ok = met["mean_pp"] >= .20 and met["positive"] >= 2
        check(official_ok == original["passed"] and len(rows) == 3, "Invalid official gate")
        if not official_ok:
            return dict(passed=False, stopped="official")
        lock = read(out / "lock.json")
        check(lock == signed_lock(out, cfg, rows, met), "Official evidence does not match the lock")
        if (out / "test.json").exists():
            cached = read(out / "test.json")
            check(cached["protocol"] == PROTOCOL and cached["lock_sha256"] == digest(out / "lock.json"),
                  "Existing test record has a different lock")
            return cached
    reproduced, buffers = [], []
    for u in range(3):
        row, replay = unit(root, u, 42+u, True, [cfg])
        reproduced.append(row)
        if test:
            check(row == rows[u], "Locked official CPU validation did not reproduce exactly")
            buffers.append(replay)
    met = paired(reproduced, cfg)
    if not test:
        result = dict(protocol=PROTOCOL, selected=dev["selected"], development_sha256=digest(out / "dev.json"),
                      rows=reproduced, paired=met, passed=met["mean_pp"] >= .20 and met["positive"] >= 2)
        save(out / "official.json", result)
        if result["passed"]:
            save(out / "lock.json", signed_lock(out, cfg, reproduced, met))
        return result
    # There is no test-index read before all three CPU replays match the signed validation rows.
    splitfile = root / "data" / "nofo_cache" / DATASET / "splits.npz"
    idx = checked_indices(splitfile, 0, "test", len(buffers[0].base))
    test_rows = []
    for row, rep in zip(reproduced, buffers):
        joined = np.concatenate((rep.fit, rep.valid, idx))
        check(len(joined) == len(rep.labels) == len(np.unique(joined)), "Invalid official test partition")
        target = rep.labels[idx]
        c = int(np.count_nonzero(rep.candidate[idx] == target))
        test_rows.append(dict(unit=row["unit"], seed=row["seed"], total=len(idx),
                              reference_correct=int(np.count_nonzero(rep.base[idx] == target)),
                              candidates=[dict(k=cfg[0], beta=cfg[1], correct=c)]))
    result = dict(protocol=PROTOCOL, lock_sha256=digest(out/"lock.json"), selected=dev["selected"],
                  test_indices_sha256=hashlib.sha256(np.asarray(idx, dtype="<i8").data).hexdigest(),
                  paired=paired(test_rows, cfg))
    save(out / "test.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--phase", choices=("dev", "official", "test"), required=True)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    out = args.root / "anchor"
    result = (development(args.root, out) if args.phase == "dev"
              else official_or_test(args.root, out, args.phase == "test"))
    print({k: result[k] for k in ("protocol", "selected", "passed", "stopped", "paired") if k in result},
          flush=True)


if __name__ == "__main__":
    main()
