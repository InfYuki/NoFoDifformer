"""Collect MAG training jobs from the dispatch queue and their per-run evidence."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


TRAINERS = {"large_graph_opt/mag/train": "full_batch", "large_graph_opt/mag_opt/train": "minibatch",
            "large_graph_opt/mag_opt/selftrain": "distillation",
            "large_graph_opt/mag_opt/refine": "refinement"}
DISTILLATION = {"distillation", "refinement"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def optional(path):
    return read(path) if path.is_file() else {}


def command(argv):
    # Match the actual entrypoint, never the queue job name or an argument containing "train".
    pos = 1 if argv and argv[0] == "-m" else 0
    if pos >= len(argv):
        return None
    path = str(argv[pos]).replace("\\", "/")
    path = path[:-3] if path.endswith(".py") else path
    path = path.replace(".", "/") if pos else path
    for suffix, kind in TRAINERS.items():
        if path == suffix or path.endswith("/" + suffix):
            if kind in DISTILLATION or argv[pos + 1:pos + 2] == ["train"]:
                return kind
    return None


def flag(argv, key):
    for i, value in enumerate(argv):
        if value == key:
            return argv[i + 1]
        if value.startswith(key + "="):
            return value.split("=", 1)[1]
    return None


def run_folder(stage, argv):
    parts = PurePosixPath(flag(argv, "--out").replace("\\", "/")).parts
    if "runs" not in parts:
        raise ValueError(f"Training destination outside runs/: {parts}")
    rel = parts[parts.index("runs") + 1:]
    if not rel or ".." in parts:
        raise ValueError(f"Invalid training output: {parts}")
    return stage.joinpath("runs", *rel)


def epochs(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def feature_protocol(tokens, kind, generation):
    if kind == "full_batch":
        return "full-batch entity features"
    if not tokens and kind not in DISTILLATION:
        return None
    parts = ["raw paper" if tokens == ["x"] else "paper relations"] if tokens else []
    tokens = tokens or []
    if any(t.startswith("sv_") for t in tokens):
        parts.append("structural embeddings")
    if any(t.startswith("lp_") for t in tokens):
        parts.append("cross-fitted projected relation labels")
    if any(t.startswith("class_") and t[6:7].isdigit() for t in tokens):
        parts.append("cross-fitted pooled class coordinates")
    if any(t.startswith(("class_cite_", "class_pap_", "class_pfp_")) for t in tokens):
        parts.append("cross-fitted relation class coordinates")
    if kind in DISTILLATION:
        stage = f"generation {generation}" if generation is not None else "multiple-generation"
        parts.append(stage + " unlabeled-paper distillation")
    return " + ".join(parts)


def collect_job(stage, name, job, kind, folder, owns_output):
    argv = list(map(str, job["args"]))
    exit_info = optional(stage / "logs" / (name + ".exit.json"))
    code = exit_info.get("code")
    load = lambda key: optional(folder / key) if owns_output else {}
    cfg, inputs, fit = (load(key) for key in ("config.json", "inputs.json", "result.json"))
    trace = epochs(folder / "epochs.csv") if owns_output else []
    gradients = {k: v for k, v in load("first_step_gradients.json").items() if ".freq_deltas_layers." in k}
    partial = bool((stage / "logs" / (name + ".log")).exists() or cfg)
    if code is None:
        status = "started_no_exit" if partial else "queued"
    elif code != 0:
        status = "failed"
    else:
        status = "completed" if fit and trace and cfg and inputs else "missing_evidence"
    best = max(trace, key=lambda r: int(r["valid_hits"])) if trace else {}
    if fit and best:
        if ((int(best["epoch"]), int(best["valid_hits"]), int(best["valid_count"])) !=
            (fit["epoch_best"], fit["validation_hits"], fit["validation_count"]) or
                not math.isclose(fit["validation"], fit["validation_hits"] / fit["validation_count"],
                                 rel_tol=0, abs_tol=1.e-12)):
            raise ValueError(f"Validation summary differs from the earliest best epoch in {folder}")
    last = trace[-1] if trace else {}
    legacy = kind == "full_batch"
    tokens = cfg.get("tokens", inputs.get("tokens"))
    if tokens is None and flag(argv, "--tokens"):
        tokens = flag(argv, "--tokens").split(",")
    norm = math.hypot(*gradients.values()) if gradients else None
    family = "NoFoDifformer" if legacy else cfg.get("family", flag(argv, "--family"))
    generation = 1 if kind == "distillation" else cfg.get("distillation", {}).get("generation")
    trainer = kind
    if kind == "refinement":
        trainer = f"distillation_stage{generation}" if generation is not None else "distillation_multiple_generation"
    test = load("test.json")
    # Each eligible trainer/test entrypoint writes this record after its lock and validation replay.
    if test and (not test.get("validation_replay") or not test.get("checkpoint_sha256")
                 or not test.get("predictions_sha256") or test.get("epoch") != fit.get("epoch_best")
                 or test["validation_replay"].get("hits") != fit.get("validation_hits")
                 or test["validation_replay"].get("count") != fit.get("validation_count")
                 or not math.isclose(test["accuracy"], test["hits"] / test["count"], rel_tol=0, abs_tol=1.e-12)
                 or not (test.get("lock_sha256") or (legacy and (folder / "lock.json").is_file()))):
        raise ValueError(f"Incomplete locked test record in {folder}")
    row = dict(job=name, run=folder.relative_to(stage).as_posix(), status=status, exit_code=code,
               trainer=trainer, distillation_generation=generation, model_family=family,
               feature_bank=flag(argv, "--features") or flag(argv, "--data"),
               input_protocol=feature_protocol(tokens, kind, generation), token_count=len(tokens) if tokens else None,
               graph=inputs.get("graph") or cfg.get("view"), spectrum=("learned" if legacy else cfg.get("spectrum")),
               seed=cfg.get("seed", flag(argv, "--seed")), hidden=cfg.get("hidden", cfg.get("width")),
               depth=cfg.get("depth"), heads=cfg.get("heads"), cheb_order=cfg.get("cheb_order"),
               batch_size=cfg.get("batch_size"), optimizer="Adam" if legacy else "AdamW", lr=cfg.get("lr"),
               weight_decay=cfg.get("weight_decay", cfg.get("decay")), schedule=cfg.get("schedule", "constant" if legacy else None),
               precision=cfg.get("precision", "fp32" if legacy else None), chip=job.get("chip"),
               device=fit.get("device"), parameters=fit.get("parameters"), train_count=fit.get("train_count", inputs.get("train_count")),
               epochs_observed=len(trace), epochs_planned=cfg.get("epochs"), patience=cfg.get("patience"),
               optimizer_steps=fit.get("optimizer_steps", last.get("optimizer_steps")),
               best_epoch=fit.get("epoch_best", best.get("epoch")),
               validation_hits=fit.get("validation_hits", best.get("valid_hits")),
               validation_count=fit.get("validation_count", best.get("valid_count")),
               validation_accuracy=fit.get("validation", best.get("valid_accuracy")),
               training_seconds=fit.get("elapsed_seconds", last.get("elapsed_seconds")),
               first_step_freq_gradient_l2=norm, first_step_freq_parameters_observed=len(gradients),
               peak_allocated_bytes=fit.get("peak_allocated_bytes", last.get("peak_allocated_bytes")),
               peak_reserved_bytes=fit.get("peak_reserved_bytes", last.get("peak_reserved_bytes")),
               process_peak_rss_bytes=fit.get("process_peak_rss_bytes", last.get("process_peak_rss_bytes")),
               resident_feature_bytes=fit.get("resident_feature_bytes"), pseudo_count=fit.get("pseudo_count"),
               test_hits=test.get("hits"), test_count=test.get("count"), test_accuracy=test.get("accuracy"))
    record = dict(summary=row, config=cfg, queue=job, inputs=inputs, training=fit, exit=exit_info,
                  first_step_frequency_gradients=gradients, test=test or None)
    return record, [dict(job=name, run=row["run"], **r) for r in trace]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--curves", action="store_true", help="Also save all observed training epochs to curves.csv")
    args = p.parse_args()
    stage = args.stage.resolve(strict=True)
    out = args.out.resolve()
    jobs = []
    for path in sorted((stage / "queue").glob("*.json")):
        job = read(path)
        argv = list(map(str, job["args"]))
        kind = command(argv)
        if kind:
            jobs.append((path.stem, job, kind, run_folder(stage, argv)))
    if not jobs:
        p.error("No recognized training commands in the stage queue")
    counts = Counter(f for _, _, _, f in jobs)
    records, all_epochs = [], []
    for name, job, kind, folder in jobs:
        # A failed duplicate launch can point at a previous run's result.
        owns_output = counts[folder] == 1 or optional(stage / "logs" / (name + ".exit.json")).get("code") == 0
        record, trace = collect_job(stage, name, job, kind, folder, owns_output)
        records.append(record)
        all_epochs.extend(trace)
    out.mkdir(parents=True, exist_ok=True)
    names = ["records.json", "validation.csv"] + (["curves.csv"] if args.curves else [])
    if any((out / n).exists() or (out / n).is_symlink() for n in names):
        p.error("At least one requested output file exists; choose a fresh destination")
    with TemporaryDirectory(dir=out, prefix="mag-collect-") as tmp:
        files = Path(tmp)
        write_csv(files / "validation.csv", [r["summary"] for r in records])
        if args.curves:
            write_csv(files / "curves.csv", all_epochs)
        summary = dict(training_jobs=len(records), statuses=dict(Counter(r["summary"]["status"] for r in records)),
                       records=records)
        (files / "records.json").write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n",
                                            encoding="utf-8")
        for name in names:
            os.link(files / name, out / name)
    print(f"Collected {len(records)} training jobs, {len(all_epochs)} recorded epochs: {out}")


if __name__ == "__main__":
    main()
