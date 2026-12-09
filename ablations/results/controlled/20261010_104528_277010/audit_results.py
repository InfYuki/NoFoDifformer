"""Read-only audit of a completed batch; never run inference or training."""

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    batch = Path(sys.argv[1]).resolve()
    project = batch.parents[3]
    datasets = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
    variants = ("fixed_harmonic", "frozen_initial", "learned_initial", "learned_harmonic",
                "spectral_mlp", "single_additive", "matched_multiple")
    audited = []
    manifests = []
    for dataset in datasets:
        directory = batch / dataset
        manifest = json.loads((directory / "manifest.json").read_text())
        require(manifest["status"] == "complete", f"Incomplete dataset {dataset}")
        require(digest(project / "data" / f"{dataset}.pt") == manifest["data_sha256"],
                f"Data changed: {dataset}")
        for source, checksum in manifest["source_sha256"].items():
            require(digest(directory / "source" / source) == checksum, f"Snapshot changed: {source}")
            require(digest(project / source) == checksum, f"Current source changed: {source}")
        manifests.append({"dataset": dataset, "started_utc": manifest["started_utc"],
                          "finished_utc": manifest["finished_utc"], "config": manifest["config"]})
        for seed in range(1, 11):
            with np.load(directory / "splits" / f"split_{seed:02d}" / "split.npz") as saved:
                splits = {name: saved[name].copy() for name in ("train", "valid", "test")}
            joined = np.concatenate(list(splits.values()))
            require(len(np.unique(joined)) == len(joined) and np.array_equal(
                    np.sort(joined), np.arange(len(joined))), f"Invalid split {dataset}/{seed}")
            results = {}
            for variant in variants:
                run = directory / variant / f"split_{seed:02d}"
                result = json.loads((run / "result.json").read_text())
                require(result["test_evaluations"] == 1 and result["status"] == "complete",
                        f"Invalid status: {run}")
                trial = run / f"trial_{result['trial']:03d}"
                logs = [json.loads(line) for line in (trial / "train.jsonl").read_text().splitlines()]
                require([r["epoch"] for r in logs] == list(range(1, result["epochs_ran"] + 1)),
                        f"Missing training epochs: {run}")
                best = min(logs, key=lambda row: row["val_loss"])
                require(best["epoch"] == result["best_epoch"]
                        and best["val_loss"] == result["val_loss"]
                        and best["val_accuracy"] == result["val_accuracy"], f"Checkpoint selection: {run}")
                require((trial / "best.pt").is_file(), f"Missing checkpoint: {run}")
                with np.load(run / "test_predictions.npz") as pred:
                    require(np.array_equal(pred["indices"], splits["test"]), f"Test indices: {run}")
                    measured = float(np.mean(pred["logits"].argmax(-1) == pred["labels"]))
                require(abs(measured - result["test_accuracy"]) < 1e-7, f"Test score: {run}")
                with np.load(trial / "spectral_initial.npz") as initial, np.load(trial / "spectral_best.npz") as final:
                    if variant in ("fixed_harmonic", "frozen_initial"):
                        for name in initial.files:
                            if name.startswith("omega_"):
                                require(np.array_equal(initial[name], final[name]), f"Frozen bank changed: {run}")
                    if variant in ("fixed_harmonic", "learned_harmonic"):
                        for name in initial.files:
                            if name.startswith("omega_"):
                                require(np.max(np.abs(initial[name] - np.arange(1, len(initial[name]) + 1))) < 1e-5,
                                        f"Harmonic initialization: {run}")
                if variant == "spectral_mlp":
                    require(result["spectral_trainable"] == result["reference_spectral_trainable"],
                            f"MLP parameter budget: {run}")
                results[variant] = result
                audited.append({"dataset": dataset, "variant": variant, "split_seed": seed,
                                "test_accuracy": result["test_accuracy"], "best_epoch": result["best_epoch"],
                                "epochs_ran": result["epochs_ran"],
                                "spectral_trainable": result["spectral_trainable"],
                                "spectral_total": result["spectral_total"],
                                "total_trainable": result["total_trainable"],
                                "total_parameters": result["total_parameters"]})
            require(len({r["common_initial_sha256"] for r in results.values()}) == 1,
                    f"Different common initial weights: {dataset}/{seed}")
            require(len({r["split_sha256"] for r in results.values()}) == 1,
                    f"Unpaired split: {dataset}/{seed}")
            for name in ("single_additive", "matched_multiple"):
                r = results[name]
                require(r["L_K"] * r["K"] * r["N_f"] == manifest["config"]["num_layers"]
                        * manifest["config"]["k"] * manifest["config"]["num_freq"], f"Depth budget: {dataset}/{seed}")
            reference = results["learned_initial"]
            if manifest["config"]["num_layers"] == 1:
                require(reference["test_accuracy"] == results["single_additive"]["test_accuracy"],
                        f"Duplicate one-layer control differs: {dataset}/{seed}")
    require(len(audited) == 420, "Expected 420 audited runs")
    report = {"status": "passed", "runs": len(audited), "cells": 42, "splits_per_cell": 10,
              "audited_utc": datetime.now(timezone.utc).isoformat(), "inference_repeated": False,
              "training_repeated": False, "datasets": manifests,
              "checks": ["complete coverage", "data/source SHA-256", "paired partition indices",
                         "common-module initialization", "all epoch logs and best validation checkpoint",
                         "accuracy recomputed from saved predictions", "frozen/harmonic frequency banks",
                         "exact MLP parameter budget", "matched depth-frequency product",
                         "identical single-layer reference control"]}
    (batch / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (batch / "raw_runs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(audited)
    print(json.dumps({"status": report["status"], "audited_runs": len(audited)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
