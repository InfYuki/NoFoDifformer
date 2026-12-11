"""Export the explicitly queued MAG paper training candidates and their epoch curves."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


ENTRYPOINTS = {"large_graph_opt/mag/train", *("large_graph_opt/mag_paper/" + name for name in
               ("train", "sampled", "attention_train", "polynomial_train", "grouped_train"))}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def optional(path):
    return read(path) if path.is_file() else {}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_command(argv):
    # Queue workers prepend the Python executable. Also accept an explicit
    # Python invocation in a copied dispatch record.
    tokens = list(map(str, argv))
    if tokens and PurePosixPath(tokens[0].replace("\\", "/")).name in ("python", "python3", "python.exe"):
        tokens = tokens[1:]
    while tokens and tokens[0] in ("-B", "-u", "-Bu", "-uB"):
        tokens = tokens[1:]
    module = tokens[:1] == ["-m"]
    if module:
        tokens = tokens[1:]
    if len(tokens) < 2 or tokens[1] != "train":
        return None, {}
    name = tokens[0].replace("\\", "/")
    if module:
        name = name.replace(".", "/")
    elif name.endswith(".py"):
        name = name[:-3]
    parts = PurePosixPath(name).parts
    if "large_graph_opt" not in parts or ".." in parts:
        return None, {}
    name = "/".join(parts[parts.index("large_graph_opt"):])
    params = {}
    i = 2
    while i < len(tokens):
        key, eq, val = tokens[i].partition("=")
        if key.startswith("--"):
            if not eq and i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 1
                val = tokens[i]
            params[key[2:].replace("-", "_")] = val if val or eq else True
        i += 1
    return name, params


def run_rel(out):
    parts = PurePosixPath(str(out).replace("\\", "/")).parts
    if "runs" not in parts or ".." in parts:
        raise ValueError(f"Training output outside runs/: {out}")
    rel = parts[parts.index("runs"):]
    if len(rel) < 2:
        raise ValueError(f"Missing run name in {out}")
    return "/".join(rel)


def data_metadata(stage, raw):
    if not raw:
        return None
    path = Path(raw)
    options = [path] if path.is_absolute() else [stage / path]
    # The container mounts the stage at /workspace/<stage-name>.
    parts = PurePosixPath(str(raw).replace("\\", "/")).parts
    if len(parts) >= 3 and parts[1] == "workspace" and parts[2] == stage.name:
        options.append(stage.joinpath(*parts[3:]))
    return next((p / "metadata.json" for p in options if (p / "metadata.json").is_file()), None)


def read_trace(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for i, r in enumerate(rows, 1):
        if (int(r["epoch"]) != i or int(r["valid_count"]) <= 0 or not 0 <= int(r["valid_hits"]) <= int(r["valid_count"])
                or not math.isclose(float(r["valid_accuracy"]), int(r["valid_hits"]) / int(r["valid_count"]), abs_tol=1e-12)):
            raise ValueError(f"Inconsistent validation trace at {path} epoch {i}")
    return rows


def test_score(folder, fit, lock):
    test = optional(folder / "test.json")
    if not test:
        return {}
    if (not fit or not lock or test.get("split") != "test" or test["epoch"] != lock["epoch"]
            or not 0 <= test["hits"] <= test["count"] or test["count"] <= 0
            or not math.isclose(test["accuracy"], test["hits"] / test["count"], abs_tol=1e-12)
            or test["validation_replay"]["hits"] != lock["validation_hits"]
            or test["validation_replay"]["count"] != lock["validation_count"]
            or test["checkpoint_sha256"] != lock["checkpoint_sha256"]
            or sha(folder / "best.pt") != test["checkpoint_sha256"]
            or sha(folder / "test_predictions.npy") != test["predictions_sha256"]
            or ("lock_sha256" in test and test["lock_sha256"] != sha(folder / "lock.json"))):
        raise ValueError(f"Test result does not match its frozen checkpoint and predictions at {folder}")
    return test


def collect(stage):
    jobs = []
    destinations = defaultdict(list)
    foreign = set()
    for path in sorted((stage / "queue").glob("*.json")):
        job = read(path)
        entry, flags = parse_command(job["args"])
        if entry not in ENTRYPOINTS:
            if entry and "out" in flags and "runs" in PurePosixPath(flags["out"].replace("\\", "/")).parts:
                foreign.add(run_rel(flags["out"]))
            continue
        rel = run_rel(flags.get("out"))
        end = optional(stage / "logs" / (path.stem + ".exit.json"))
        jobs.append((path.stem, entry, rel, flags, job, end))
        destinations[rel].append((path.stem, end.get("code")))
    if not jobs:
        raise ValueError(f"No eligible training jobs in {stage / 'queue'}")
    owners = {}
    for rel, attempts in destinations.items():
        winners = [job for job, code in attempts if code == 0]
        if len(winners) > 1 or rel in foreign:
            raise ValueError(f"Ambiguous training artifact ownership at {rel}")
        owners[rel] = attempts[0][0] if len(attempts) == 1 else next(iter(winners), None)
    candidates, curves, metadata = [], [], {}
    for name, entry, rel, flags, job, end in jobs:
        folder = stage / rel
        owned = owners[rel] == name
        def load(filename):
            return optional(folder / filename) if owned else {}
        cfg, fit, inputs, lock = (load(f + ".json") for f in ("config", "result", "inputs", "lock"))
        if "distillation" in cfg or "tokens" in cfg or "tokens" in inputs:
            raise ValueError(f"Unexpected non-paper model artifacts at {folder}")
        if "seed" in cfg and "seed" in flags and int(cfg["seed"]) != int(flags["seed"]):
            raise ValueError(f"Queue and saved seed differ at {folder}")
        trace = read_trace(folder / "epochs.csv") if owned else []
        best = max(trace, key=lambda r: int(r["valid_hits"])) if trace else {}
        if fit and (not best or (fit["epoch_best"], fit["validation_hits"], fit["validation_count"]) !=
                    tuple(int(best[k]) for k in ("epoch", "valid_hits", "valid_count"))):
            raise ValueError(f"Result differs from earliest best epoch at {folder}")
        if lock and (lock["epoch"], lock["validation_hits"], lock["validation_count"]) != (
                fit.get("epoch_best"), fit.get("validation_hits"), fit.get("validation_count")):
            raise ValueError(f"Validation lock differs from result at {folder}")
        last = trace[-1] if trace else {}
        gradients = {k: v for k, v in load("first_step_gradients.json").items() if "freq_deltas_layers." in k}
        test = test_score(folder, fit, lock) if owned else {}
        log = stage / "logs" / (name + ".log")
        code = end.get("code")
        status = ("failed" if code not in (None, 0) else "complete" if code == 0 and cfg and inputs and fit and lock and trace
                  else "missing_evidence" if code == 0 else "started_no_exit" if log.is_file() or cfg else "queued")
        view = flags.get("data")
        if view not in metadata:
            meta_path = data_metadata(stage, view)
            meta = read(meta_path) if meta_path else {}
            metadata[view] = (sha(meta_path) if meta_path else None, meta)
        meta_sha, meta = metadata[view]
        if meta_sha and inputs.get("metadata_sha256") and meta_sha != inputs["metadata_sha256"]:
            raise ValueError(f"Current data metadata differs from frozen inputs at {folder}")
        paper_input = meta.get("paper_input", meta.get("standardization", {}))
        seed = cfg.get("seed", flags.get("seed", 42))
        control = dict(entrypoint=entry, config={k: v for k, v in cfg.items() if k != "seed"},
                       inputs=inputs) if cfg and inputs else {}
        simple = {k: v for k, v in flags.items() if k not in ("seed", "out", "device")}
        cli_control = hashlib.sha256(encoded([entry, simple]).encode()).hexdigest()
        prefix = dict(job=name, run=rel, entrypoint=entry, seed=seed,
                      control_id=hashlib.sha256(encoded(control).encode()).hexdigest() if control else None,
                      cli_control_id=cli_control)
        row = dict(**prefix, status=status, owns_run_artifacts=owned, exit_code=code, chip=job.get("chip"),
                   device=fit.get("device"), exit_finished=end.get("finished"), queue_args_json=encoded(job["args"]),
                   queue_record_json=encoded(job), config_json=encoded(cfg), data_view=view, data_metadata_sha256=meta_sha,
                   input_channels_json=encoded(paper_input), input_hashes_json=encoded(inputs),
                   architecture=cfg.get("architecture", flags.get("architecture", "band_residual" if entry.endswith("/train") else "original")),
                   attention=cfg.get("attention", flags.get("attention")), spectral_groups=cfg.get("spectral_groups"),
                   width=cfg.get("width", flags.get("width")), depth=cfg.get("depth", flags.get("depth")),
                   heads=cfg.get("heads", flags.get("heads")), rank=inputs.get("rank"), order=cfg.get("order"),
                   k=cfg.get("k"), num_freq=cfg.get("num_freq"), epochs_planned=cfg.get("epochs", flags.get("epochs")),
                   epochs_observed=len(trace), batch_size=cfg.get("batch_size"), parameters=fit.get("parameters"),
                   optimizer_steps=fit.get("optimizer_steps", last.get("optimizer_steps")),
                   best_epoch=best.get("epoch"), validation_hits=best.get("valid_hits"), validation_count=best.get("valid_count"),
                   validation_accuracy=best.get("valid_accuracy"), training_seconds=fit.get("elapsed_seconds", last.get("elapsed_seconds")),
                   frequency_gradient_l2=math.hypot(*gradients.values()) if gradients else None,
                   first_step_frequency_gradients_json=encoded(gradients), peak_allocated_bytes=fit.get("peak_allocated_bytes", last.get("peak_allocated_bytes")),
                   peak_reserved_bytes=fit.get("peak_reserved_bytes", last.get("peak_reserved_bytes")),
                   process_peak_rss_bytes=fit.get("process_peak_rss_bytes", last.get("process_peak_rss_bytes")),
                   checkpoint_sha256=lock.get("checkpoint_sha256"), test_hits=test.get("hits"), test_count=test.get("count"),
                   test_accuracy=test.get("accuracy"), test_predictions_sha256=test.get("predictions_sha256"),
                   lock_sha256=sha(folder / "lock.json") if lock else None, log_sha256=sha(log) if log.is_file() else None)
        candidates.append(row)
        curves.extend(dict(**prefix, **r) for r in trace)
    return candidates, curves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    candidates, curves = collect(args.stage.resolve(strict=True))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="paper-candidates-", dir=out) as temp:
        files = []
        for name, rows in (("paper_candidates.csv", candidates), ("paper_curves.csv", curves)):
            path = Path(temp) / name
            fields = list(dict.fromkeys(k for r in rows for k in r)) or ["job", "run", "entrypoint", "seed", "epoch"]
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            files.append(path)
        for path in files:
            os.replace(path, out / path.name)
    print(f"Recorded {len(candidates)} eligible jobs and {len(curves)} epochs in {out}")


if __name__ == "__main__":
    main()
