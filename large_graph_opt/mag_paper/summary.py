"""Verify explicitly selected full-graph MAG runs against OGB's v2 ZIP on CPU."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import statistics
from zipfile import ZipFile

import numpy as np
import torch

if __package__:
    from large_graph_opt.mag import audit
else:
    # Keep the standalone path usable without the training archive on PYTHONPATH.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from large_graph_opt.mag import audit


def npy_hash(array):
    stream = io.BytesIO()
    np.save(stream, np.ascontiguousarray(array, dtype=np.int64), allow_pickle=False)
    return hashlib.sha256(stream.getbuffer()).hexdigest()


def partitions(path):
    if audit.sha(path) != audit.MAG_SHA256:
        raise ValueError("ZIP does not match the official ogbn-mag v2 archive SHA-256")
    with ZipFile(path) as archive:
        labels = audit.raw_ids(archive, "raw/node-label/paper/node-label.csv.gz")
        years = audit.raw_ids(archive, "raw/node-feat/paper/node_year.csv.gz")
        if labels.shape != (audit.COUNTS["paper"],) or years.shape != labels.shape:
            raise ValueError("Unexpected official paper label/year table shape")
        result = {}
        for name in ("valid", "test"):
            ids = audit.raw_ids(archive, f"split/time/paper/{name}.csv.gz")
            count, lo, hi = audit.SPLITS[name]
            if (ids.shape != (count,) or ids.min() < 0 or ids.max() >= len(labels) or np.unique(ids).size != count
                    or (int(years[ids].min()), int(years[ids].max())) != (lo, hi)):
                raise ValueError(f"Invalid official {name} partition")
            y = labels[ids]
            result[name] = y, dict(ids_sha256=npy_hash(ids), labels_sha256=npy_hash(y), count=count,
                                   year_min=lo, year_max=hi)
        return result


def source_hashes(path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(version).hexdigest() for version in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def correct(path, truth):
    pred = np.load(path, allow_pickle=False)
    if (pred.shape != truth.shape or pred.dtype.kind not in "iu" or pred.min() < 0 or pred.max() >= 349):
        raise ValueError(f"Invalid venue prediction vector at {path}")
    return pred == truth


def verify(folder, sources, parts):
    cfg, result, lock, test, inputs = [audit.read(folder / filename) for filename in
                                        ("config.json", "result.json", "lock.json", "test.json", "inputs.json")]
    matches = [name for name, hashes in sources.items() if inputs["train_source_sha256"] in hashes]
    if (len(matches) != 1 or cfg["view"] != "full" or inputs["view"] != "full" or inputs["split"] != "time"
            or inputs["nodes"] != sum(audit.COUNTS.values()) or inputs["train_count"] != audit.SPLITS["train"][0]):
        raise ValueError(f"Run does not match an allowed full-graph implementation and protocol: {folder}")
    expected_files = {"best.pt": "checkpoint_sha256", "inputs.json": "inputs_sha256"}
    extra = {"config.json": "config_sha256", "result.json": "result_sha256",
             "valid_predictions.npy": "validation_predictions_sha256"}
    if matches[0] != "mag/train.py":
        expected_files.update(extra)
    else:
        expected_files.update({k: v for k, v in extra.items() if v in lock})
    if any(audit.sha(folder / fname) != lock[key] for fname, key in expected_files.items()):
        raise ValueError(f"Run artifact differs from its validation lock: {folder}")
    ckpt = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    saved_cfg = ckpt["config"]
    if {k: v for k, v in saved_cfg.items() if k != "seed"} != {k: v for k, v in cfg.items() if k != "seed"}:
        raise ValueError(f"Archived checkpoint configuration differs from config.json: {folder}")
    candidates = [(name, rec["seed"]) for name, rec in (("config.json", cfg), ("checkpoint", saved_cfg),
                  ("result.json", result)) if rec.get("seed") is not None]
    if not candidates and matches[0] == "mag/train.py":
        match = re.search(r"(?:^|[_-])s(?:eed)?[_-]?(\d+)(?:$|[_-])", folder.name, re.I)
        if match:
            candidates.append(("historical run directory name", int(match.group(1))))
    if not candidates or len({int(v) for _, v in candidates}) != 1:
        raise ValueError(f"Missing or contradictory run seed at {folder}")
    seed_source, seed = candidates[0]
    with (folder / "epochs.csv").open(encoding="utf-8", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    ny = len(parts["valid"][0])
    if (not epochs or [int(r["epoch"]) for r in epochs] != list(range(1, len(epochs) + 1))
            or any(int(r["valid_count"]) != ny or not 0 <= int(r["valid_hits"]) <= ny for r in epochs)
            or len(epochs) > cfg["epochs"]):
        raise ValueError(f"Invalid official validation trace: {folder}")
    best = max(epochs, key=lambda r: int(r["valid_hits"]))
    best_hits, epoch = int(best["valid_hits"]), int(best["epoch"])
    if (not all(v == epoch for v in (result["epoch_best"], lock["epoch"], ckpt["epoch"], test["epoch"]))
            or not all(r["hits"] == best_hits and r["count"] == ny for r in (ckpt["valid"], test["validation_replay"]))
            or not all(r["validation_hits"] == best_hits and r["validation_count"] == ny for r in (result, lock))
            or not math.isclose(result["validation"], best_hits / ny, abs_tol=1e-12)
            or inputs["valid_count"] != ny or test["checkpoint_sha256"] != lock["checkpoint_sha256"]
            or test.get("lock_sha256", audit.sha(folder / "lock.json")) != audit.sha(folder / "lock.json")
            or (result["optimizer_steps"] != int(epochs[-1]["optimizer_steps"]))):
        raise ValueError(f"Earliest validation maximum or test replay differs from lock: {folder}")
    pred_path = folder / "test_predictions.npy"
    truth, partition = parts["test"]
    if (test["split"] != "test" or any(test["test_inputs"].get(k) != v for k, v in partition.items())
            or audit.sha(pred_path) != test["predictions_sha256"]):
        raise ValueError(f"Test split provenance or prediction SHA mismatch: {folder}")
    mask = correct(pred_path, truth)
    hits = int(mask.sum())
    if (hits != test["hits"] or len(mask) != test["count"] or
            not math.isclose(test["accuracy"], hits / len(mask), abs_tol=1e-12)):
        raise ValueError(f"Official ZIP test-label recomputation differs: {folder}")
    valid_path = folder / "valid_predictions.npy"
    if valid_path.is_file() and correct(valid_path, parts["valid"][0]).sum() != best_hits:
        raise ValueError(f"Official ZIP validation-label recomputation differs: {folder}")
    details = dict(entrypoint=matches[0], seed=int(seed), seed_source=seed_source, path=str(folder.resolve()),
                   architecture=cfg.get("architecture", "band_residual"), rank=inputs.get("rank"),
                   chebyshev_order=inputs.get("order"), epochs=len(epochs),
                   optimizer_steps=result["optimizer_steps"], best_epoch=epoch, parameters=result.get("parameters"),
                   elapsed_seconds=result.get("elapsed_seconds"), peak_allocated_bytes=result.get("peak_allocated_bytes"),
                   peak_reserved_bytes=result.get("peak_reserved_bytes"),
                   validation_hits=best_hits, validation_count=ny, validation_accuracy=best_hits / ny,
                   validation_evidence="Official ZIP labels and per-paper predictions" if valid_path.is_file()
                   else "Epoch trace, checkpoint, validation lock and frozen full-graph replay counts",
                   test_hits=hits, test_count=len(mask), test_accuracy=hits / len(mask),
                   checkpoint_sha256=lock["checkpoint_sha256"], lock_sha256=audit.sha(folder / "lock.json"),
                   input_sha256=lock["inputs_sha256"], predictions_sha256=test["predictions_sha256"])
    settings = dict(config={k: v for k, v in cfg.items() if k != "seed"}, inputs=inputs)
    return details, settings, mask


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values) > 1 else None)


def summarize(groups):
    reports, pairs = {}, []
    for name, entries in groups.items():
        if (len({entry[0]["seed"] for entry in entries}) != len(entries)
                or any(entry[1] != entries[0][1] for entry in entries)):
            raise ValueError(f"Repeated seed or differing training configuration, data or basis in {name}")
        rows = sorted((entry[0] for entry in entries), key=lambda r: r["seed"])
        reports[name] = dict(runs=rows, settings=entries[0][1],
                             validation=stats([r["validation_accuracy"] for r in rows]),
                             test=stats([r["test_accuracy"] for r in rows]))
    for first, second in itertools.combinations(groups, 2):
        a = {r["seed"]: (r, mask) for r, _, mask in groups[first]}
        b = {r["seed"]: (r, mask) for r, _, mask in groups[second]}
        seeds = sorted(a.keys() & b.keys())
        records = []
        for seed in seeds:
            ar, am = a[seed]
            br, bm = b[seed]
            records.append(dict(seed=seed, first_only_correct=int(np.sum(am & ~bm)),
                                second_only_correct=int(np.sum(bm & ~am)), both_correct=int(np.sum(am & bm)),
                                both_wrong=int(np.sum(~am & ~bm)), test_count=len(am),
                                test_gain_pp=100 * (br["test_hits"] - ar["test_hits"]) / len(am),
                                validation_gain_pp=100 * (br["validation_hits"] - ar["validation_hits"]) / br["validation_count"]))
        pairs.append(dict(first=first, second=second, paired_seeds=seeds, unpaired_seeds=sorted(a.keys() ^ b.keys()),
                          per_seed=records, test_gain_pp=stats([r["test_gain_pp"] for r in records]) if seeds else None,
                          validation_gain_pp=stats([r["validation_gain_pp"] for r in records]) if seeds else None))
    return reports, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, required=True)
    for kind in ("mag", "mag-paper"):
        p.add_argument("--" + kind, nargs=2, action="append", metavar=("GROUP", "SELECTED_RUN"), default=[])
    p.add_argument("--paper-entry", type=Path, action="append", default=[],
                   help="Additional mag_paper training source for an explicitly selected run")
    p.add_argument("--out", type=Path, required=True, help="Fresh output JSON")
    args = p.parse_args()
    if not args.mag and not args.mag_paper:
        p.error("Specify at least one selected --mag or --mag-paper run")
    if args.out.exists():
        raise FileExistsError(args.out)
    here = Path(__file__).resolve().parent
    entries = ("train.py", "sampled.py", "polynomial_train.py", "attention_train.py", "grouped_train.py")
    paper_sources = [here / name for name in entries if (here / name).is_file()] + list(args.paper_entry)
    if any(path.resolve().parent != here or path.suffix != ".py" for path in paper_sources):
        p.error("--paper-entry must refer to a source .py in mag_paper")
    allowed = {"mag": {"mag/train.py": source_hashes(here.parent / "mag" / "train.py")},
               "mag_paper": {"mag_paper/" + path.name: source_hashes(path) for path in paper_sources}}
    parts = partitions(args.zip)
    groups, seen = {}, set()
    for kind, selected in (("mag", args.mag), ("mag_paper", args.mag_paper)):
        for name, folder in selected:
            entry = verify(Path(folder), allowed[kind], parts)
            checkpoint = entry[0]["checkpoint_sha256"]
            if checkpoint in seen:
                raise ValueError(f"Same selected checkpoint listed twice: {folder}")
            seen.add(checkpoint)
            groups.setdefault(name, []).append(entry)
    results, pairs = summarize(groups)
    report = dict(dataset="ogbn-mag v2", source_sha256=audit.MAG_SHA256, splits={k: v[1] for k, v in parts.items()},
                  accuracy_units="fraction", paired_gain_units="percentage points, second minus first",
                  dispersion="Sample SD across unique training seeds (ddof=1); undefined for one seed",
                  groups=results, pairs=pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v["test"] for k, v in results.items()}), flush=True)


if __name__ == "__main__":
    main()
