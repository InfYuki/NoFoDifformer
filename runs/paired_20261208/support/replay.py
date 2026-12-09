"""Reload every sealed 20261208 confirmation checkpoint and verify both sets of logits.

From the delivered repro directory:
  python -B ../support/replay.py ../results --repo . --device cuda:0 --receipt ../weight_replay.json
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np


DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
METHODS = ("nofo", "grok")
CONFIRM = tuple(range(261208201, 261208211))
DEV = tuple(range(261208101, 261208104))
UPSTREAM = "grokformer_reproduction/upstream/model.py"
UPSTREAM_SHA = "75603283b966eb08574549e034f0ea8a042780c20889823f23513204689fa74f"
LEGACY_SOURCE_FILES = {
    "ablations/protocol.py", "ablations/models.py", "models/nofo_multiscale.py",
    "models/nofo_output_filter.py", "models/model_DTGFKAN.py", "models/nofo_experimental.py",
    "scripts/train_nofo_candidates.py", UPSTREAM, "experiments_20261208/data_protocol.py",
    "experiments_20261208/fit.py", "experiments_20261208/run.py",
    "experiments_20261208/search_space.py", "experiments_20261208/spaces.json",
}
SOURCE_FILES = LEGACY_SOURCE_FILES | {"nofo_device.py"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, location, message):
    if not ok:
        raise ValueError(f"{location}: {message}")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path, expected):
    require(digest(path) == expected, path, "SHA-256 mismatch")


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def gate(out, repo):
    """Verify the complete global seal and every input file before any model forward."""
    done = read(out / "completed.json")
    require(done["version"] == "20261208", out, "version")
    verify_file(out / "refit_seal.json", done["seal_sha256"])
    seal = read(out / "refit_seal.json")
    verify_file(out / "global_freeze.json", seal["freeze_sha256"])
    freeze = read(out / "global_freeze.json")
    verify_file(out / "protocol.json", freeze["protocol_sha256"])
    p = read(out / "protocol.json")
    require(p["version"] == done["version"] and p["pool_seed"] == 261208001 and
            p["dev_seeds"] == list(DEV) and p["confirm_seeds"] == list(CONFIRM) and
            p["arms"] == list(METHODS) and set(p["datasets"]) == set(DATASETS) and
            p["candidates"] == 24 and p["epoch_cap"] == 2000 and p["patience"] == 200 and
            p["deterministic"] and not p["tf32"], out, "unexpected training protocol")
    fits = {f"{ds}/{m}/{s}" for ds in DATASETS for m in METHODS for s in CONFIRM}
    choices = {f"{ds}/{m}/{i}" for ds in DATASETS for m in METHODS for i in range(24)}
    require(set(done["tests"]) == set(seal["results"]) == fits and set(freeze["search_summaries"]) == choices,
            out, "expected 120 paired fit/test records and 288 candidate summaries")
    require(set(freeze["winners"]) == set(DATASETS) and
            all(set(v) == set(METHODS) for v in freeze["winners"].values()), out, "expected twelve winners")
    roster = set(p["source_sha256"])
    require(roster in (LEGACY_SOURCE_FILES, SOURCE_FILES) and p["source_sha256"][UPSTREAM] == UPSTREAM_SHA,
            out, "frozen source roster or official GrokFormer source")
    if p["device"].split(":")[0] == "npu":
        require(roster == SOURCE_FILES and p.get("hf32_matmul") is False and p.get("hf32_conv") is False
                and p.get("torch_npu"), out, "expected the sealed NPU runtime and disabled HF32")
    for name, sha in p["source_sha256"].items():
        verify_file(repo / name, sha)
    space = read(repo / "experiments_20261208/spaces.json")
    commit = (repo / "grokformer_reproduction/upstream_commit.txt").read_text(encoding="utf8").strip()
    result = {}
    for ds in DATASETS:
        ds_dir = out / ds
        require(set(p["datasets"][ds]) == {"data.json", "indices.npz", "splits.json", "pool.json"},
                ds_dir, "data files")
        for name, sha in p["datasets"][ds].items():
            verify_file(ds_dir / name, sha)
        meta = read(ds_dir / "data.json")
        verify_file(repo / "data" / (ds + ".pt"), meta["cache_sha256"])
        if ds == "actor":
            raw = repo / "node_raw_data/actor/raw"
            verify_file(raw / "out1_graph_edges.txt", meta["actor_alignment"]["edges_sha256"])
            verify_file(raw / "out1_node_feature_label.txt", meta["actor_alignment"]["nodes_sha256"])
        split_meta = read(ds_dir / "splits.json")
        for m in METHODS:
            arm = space[ds][m]
            require(arm["upstream_commit"] == commit and arm["source_sha256"][UPSTREAM] == UPSTREAM_SHA,
                    ds_dir, "upstream revision")
            verify_file(repo / "grokformer_reproduction/upstream_commit.txt",
                        arm["source_sha256"]["grokformer_reproduction/upstream_commit.txt"])
            candidates = arm["candidates"]
            require([c["id"] for c in candidates] == list(range(24)), ds_dir, "candidate IDs")
            scored = []
            for c in candidates:
                directory = ds_dir / m / "dev" / ("%02d" % c["id"])
                verify_file(directory / "summary.json", freeze["search_summaries"][f"{ds}/{m}/{c['id']}"])
                summary = read(directory / "summary.json")
                require(summary["candidate_id"] == c["id"] and summary["config"] == c["config"] and
                        math.isfinite(summary["val_accuracy"]) and math.isfinite(summary["val_loss"]),
                        directory, "candidate identity and validation metrics")
                scored.append((summary["val_accuracy"], summary["val_loss"], c))
            acc, loss, best = min(scored, key=lambda v: (-v[0], v[1], v[2]["id"]))
            require(freeze["winners"][ds][m] == dict(best, mean_dev_accuracy=acc, mean_dev_ce=loss),
                    ds_dir, "winner does not follow the frozen rule")
            for seed in CONFIRM:
                key = f"{ds}/{m}/{seed}"
                folder = ds_dir / m / "confirm" / str(seed)
                verify_file(folder / "result.json", seal["results"][key])
                verify_file(folder / "test.json", done["tests"][key])
                fit, test = read(folder / "result.json"), read(folder / "test.json")
                require(all(v["seed"] == seed and v["dataset"] == ds and v["method"] == m and
                            v["candidate_id"] == best["id"] for v in (fit, test)) and
                        fit["phase"] == "confirm" and fit["config"] == best["config"] and
                        fit["protocol_sha256"] == freeze["protocol_sha256"] and
                        fit["split_hashes"] == split_meta[str(seed)]["index_sha256"] and
                        test["fit_sha256"] == seal["results"][key] and test["seal_sha256"] == done["seal_sha256"],
                        folder, "fit/test configuration, split or seal")
                require(set(fit["files"]) == {"best.pt", "history.npz", "val.npz"}, folder, "fit files")
                for name, sha in fit["files"].items():
                    verify_file(folder / name, sha)
                verify_file(folder / "test.npz", test["test_sha256"])
                result[key] = (fit, test)
    links = dict(completed_sha256=digest(out / "completed.json"), refit_seal_sha256=done["seal_sha256"],
                 global_freeze_sha256=seal["freeze_sha256"], protocol_sha256=freeze["protocol_sha256"],
                 official_upstream_commit=commit, source_sha256=p["source_sha256"])
    return p, freeze["winners"], result, links


def compare(z, archive, y, idx, expected_accuracy, atol, rtol):
    with np.load(archive, allow_pickle=False) as stored:
        require(set(stored) == {"index", "labels", "logits"}, archive, "prediction archive fields")
        ids, labels, saved = stored["index"], stored["labels"], stored["logits"]
    require(ids.dtype.kind in "iu" and labels.dtype.kind in "iu" and np.array_equal(idx, ids)
            and np.array_equal(labels, y[idx]), archive, "stored node IDs or ground-truth labels")
    require(z.shape == saved.shape and z.dtype == saved.dtype and z.ndim == 2 and
            len(z) == len(idx) and len(z) and np.isfinite(z).all() and np.isfinite(saved).all(),
            archive, "invalid or nonfinite logit tensor")
    actual = z.astype(np.float64)
    ref = saved.astype(np.float64)
    max_diff = float(np.max(np.abs(actual-ref)))
    require(np.allclose(actual, ref, atol=atol, rtol=rtol), archive,
            f"forward logits differ (max absolute difference {max_diff:g}, atol={atol:g}, rtol={rtol:g})")
    pred = z.argmax(1)
    require(np.array_equal(pred, saved.argmax(1)), archive, "argmax prediction mismatch")
    correct = int(np.count_nonzero(pred == labels))
    accuracy = correct/len(labels)
    require(accuracy == expected_accuracy, archive, "recomputed micro accuracy mismatch")
    return dict(nodes=len(labels), correct=correct, micro_accuracy=accuracy,
                max_logit_abs_error=max_diff, bitwise_equal=z.tobytes() == saved.tobytes(),
                all_predictions_equal=True, all_labels_equal=True, index_sha256=array_hash(ids.astype("<i8")),
                saved_logits_sha256=array_hash(saved), replay_logits_sha256=array_hash(z))


def run_graph(ds, out, repo, device, p, winners, records, atol, rtol):
    import torch
    from experiments_20261208.data_protocol import load_graph, make_partitions
    from experiments_20261208.fit import predict

    data = load_graph(repo, ds)
    _, splits, pool = make_partitions(data.y, data.eligible, p["pool_seed"], DEV, CONFIRM)
    require(pool == read(out / ds / "pool.json"), ds, "regenerated pools")
    y = data.y.numpy()
    nclass = int(y[data.eligible.numpy()].max())+1
    graph = tuple(v.to(device) for v in (data.e, data.u, data.x))
    del data
    meta = read(out / ds / "splits.json")
    results = {m: [] for m in METHODS}
    with np.load(out / ds / "indices.npz", allow_pickle=False) as saved_indices:
        for seed in CONFIRM:
            split = splits[seed]
            require(split.metadata == meta[str(seed)], ds, "regenerated split metadata")
            for name in ("train", "valid", "test"):
                require(np.array_equal(getattr(split, name).numpy(), saved_indices[f"{seed}_{name}"]),
                        ds, f"regenerated {name} indices, seed {seed}")
            for m in METHODS:
                key = f"{ds}/{m}/{seed}"
                fit, test = records[key]
                folder = out / ds / m / "confirm" / str(seed)
                cfg = dict(winners[ds][m]["config"])
                t = cfg.pop("t", 0.)
                state = torch.load(folder / "best.pt", map_location="cpu")
                row = dict(seed=seed, candidate_id=fit["candidate_id"], best_epoch=fit["best_epoch"],
                           checkpoint_sha256=fit["files"]["best.pt"], result_sha256=test["fit_sha256"],
                           val_npz_sha256=fit["files"]["val.npz"], test_npz_sha256=test["test_sha256"])
                for name, idx, score in (("val", split.valid, fit["val_accuracy"]),
                                         ("test", split.test, test["accuracy"])):
                    z = predict(m, cfg, state, graph, idx, nclass=nclass, t=t, grok_path=repo / UPSTREAM)
                    row[name] = compare(z.cpu().numpy(), folder / (name + ".npz"), y, idx.numpy(), score,
                                        atol, rtol)
                require((row["test"]["correct"], row["test"]["nodes"]) == (test["correct"], test["n"]),
                        folder, "archived integer test counts")
                results[m].append(row)
    return results


def legacy_runtime(device):
    require(device.split(":")[0] in ("cuda", "cpu"), device,
            "the original sealed source supports CPU and CUDA only")
    import torch
    from experiments_20261208.run import configure

    configure()
    target = torch.device(device)
    hw = torch.cuda.get_device_name(target) if target.type == "cuda" else platform.processor()
    deterministic_flag = getattr(torch, "are_deterministic_algorithms_enabled", None)
    # configure() has just explicitly enabled deterministic algorithms.
    deterministic = deterministic_flag() if deterministic_flag is not None else True
    return dict(device=str(target), hardware=hw, python=sys.version.split()[0], torch=str(torch.__version__),
                numpy=np.__version__, cuda=torch.version.cuda, cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                deterministic=deterministic, tf32=torch.backends.cuda.matmul.allow_tf32)


def runtime(device, protocol):
    legacy = "nofo_device.py" not in protocol["source_sha256"]
    # cuBLAS reads its workspace setting before the first CUDA call.
    if protocol["cublas_workspace"] and (legacy or device.split(":")[0] == "cuda"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = protocol["cublas_workspace"]
    if legacy:
        actual = legacy_runtime(device)
    else:
        from nofo_device import resolve_device
        from experiments_20261208.run import configure, runtime_metadata

        target = resolve_device(device)
        configure(target)
        actual = runtime_metadata(target)
    fields = set(actual) | ({"torch_npu", "hf32_matmul", "hf32_conv"} & protocol.keys())
    archived = {key: protocol[key] for key in sorted(fields) if key in protocol}
    return dict(training=archived, replay=actual,
                matching_fields={key: actual.get(key) == archived.get(key) for key in sorted(fields)})


def write_receipt(path, value):
    # Atomic no-clobber publication also permits a byte-equivalent repeated run.
    if path.exists():
        require(read(path) == value, path, "existing file differs from this receipt; choose a new receipt path")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".weight-replay-", dir=path.parent) as temp:
        stage = Path(temp) / "receipt.json"
        stage.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
        try:
            os.link(stage, path)
        except FileExistsError:
            require(read(path) == value, path, "concurrent receipt differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="cuda:0", help="Execution device: cpu, cuda:N or npu:N")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--cpu-atol", type=float, default=0., help="absolute logit tolerance for CPU only")
    parser.add_argument("--cpu-rtol", type=float, default=0., help="relative logit tolerance for CPU only")
    args = parser.parse_args()
    out, repo, dest = args.results.resolve(), args.repo.resolve(), args.receipt.resolve()
    if any(dest == parent or parent in dest.parents for parent in (out, repo)):
        parser.error("Write the receipt outside the sealed results and reproduction source directories")
    atol, rtol = args.cpu_atol, args.cpu_rtol
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        parser.error("CPU tolerances must be finite and nonnegative")
    if not args.device.startswith("cpu") and (atol or rtol):
        parser.error("Numeric tolerances are restricted to --device cpu")
    protocol, winners, records, links = gate(out, repo)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    env = runtime(args.device, protocol)
    by_graph = {}
    for ds in DATASETS:
        results = run_graph(ds, out, repo, env["replay"]["device"], protocol, winners, records, atol, rtol)
        by_graph[ds] = {}
        for method, rows in results.items():
            subsets = [r[k] for r in rows for k in ("val", "test")]
            by_graph[ds][method] = dict(
                config=winners[ds][method]["config"], verified_checkpoints=len(rows),
                max_logit_abs_error=max(r["max_logit_abs_error"] for r in subsets),
                bitwise_equal_subsets=sum(r["bitwise_equal"] for r in subsets), runs=rows)
        print(f"{ds}: {sum(len(rows) for rows in results.values())} checkpoints verified", flush=True)
    subsets = [r[k] for arms in by_graph.values() for model in arms.values() for r in model["runs"]
               for k in ("val", "test")]
    receipt = dict(version="20261208", tool="sealed_confirmation_weight_replay",
                   replay_code_sha256=digest(Path(__file__)), evidence=links, environment=env,
                   acceptance=dict(atol=atol, rtol=rtol, elementwise="abs(replay-reference) <= atol + rtol*abs(reference)",
                                   predictions="all argmax predictions exact", counts="integer counts and labels exact"),
                   checkpoints=len(records), prediction_archives=len(subsets),
                   bitwise_equal_archives=sum(s["bitwise_equal"] for s in subsets),
                   max_logit_abs_error=max(s["max_logit_abs_error"] for s in subsets), datasets=by_graph)
    write_receipt(dest, receipt)
    print(f"Verified {len(records)} checkpoints and {len(subsets)} prediction archives. Receipt: {dest}")


if __name__ == "__main__":
    main()
