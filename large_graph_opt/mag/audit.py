"""Independently verify a completed 195 MAG study using its raw ZIP and CPU only."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np


MAG_SHA256 = "2afe62ead87f2c301a7398796991d347db85b2d01c5442c95169372bf5a9fca4"
COUNTS = {"paper": 736389, "author": 1134649, "institution": 8740, "field_of_study": 59965}
SPLITS = {"train": (629571, 2010, 2017), "valid": (64879, 2018, 2018), "test": (41939, 2019, 2019)}
SPECTRAL_PARAM = "eig_encoder.freq_deltas_layers.0"
OOM = re.compile(r"out\s*of\s*memory|bad_alloc|MemoryError|ACL_ERROR_RT_MEMORY_ALLOCATION", re.I)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def raw_ids(archive, member):
    with archive.open("mag/" + member) as raw, gzip.GzipFile(fileobj=raw) as stream:
        return np.loadtxt(stream, dtype=np.int64, ndmin=1)


def official_partitions(archive_path, cache, meta):
    fingerprint = sha(archive_path)
    require(fingerprint == MAG_SHA256, "Official MAG v2 ZIP identity mismatch")
    require(meta["source_zip_sha256"] in (None, fingerprint), "Cache source differs from official ZIP")
    require((meta["dataset"], meta["release"], meta["num_classes"], meta["split"]) ==
            ("ogbn-mag", 2, 349, "time"), "Unexpected dataset definition")
    records, targets = {}, {}
    with ZipFile(archive_path) as z:
        labels = raw_ids(z, "raw/node-label/paper/node-label.csv.gz")
        years = raw_ids(z, "raw/node-feat/paper/node_year.csv.gz")
        n = COUNTS["paper"]
        require(labels.shape == years.shape == (n,), "Unexpected paper target/year shape")
        require(np.array_equal(np.unique(labels), np.arange(349)), "Invalid venue vocabulary")
        coverage = np.zeros(n, dtype=bool)
        for split, expected in SPLITS.items():
            ids = raw_ids(z, f"split/time/paper/{split}.csv.gz")
            require(ids.shape == (expected[0],) and ids.min() >= 0 and ids.max() < n, f"Invalid {split} IDs")
            require(np.unique(ids).size == ids.size and not coverage[ids].any(), f"Repeated {split} IDs")
            coverage[ids] = True
            y = labels[ids]
            yrange = int(years[ids].min()), int(years[ids].max())
            require(yrange == expected[1:], f"Incorrect {split} years")
            id_path, y_path = cache / f"{split}.npy", cache / f"y_{split}.npy"
            require(np.array_equal(mapped(id_path), ids), f"Cache differs from official {split} ID ordering")
            require(np.array_equal(mapped(y_path), y), f"Cache differs from official {split} targets")
            record = dict(count=int(ids.size), year_min=yrange[0], year_max=yrange[1],
                          ids_sha256=sha(id_path), labels_sha256=sha(y_path))
            require(record == meta["splits"][split], f"Cache metadata mismatch for {split}")
            records[split] = record
            targets[split] = y
        require(coverage.all(), "Official splits must cover all paper nodes exactly once")
    return dict(source_sha256=fingerprint, partitions=records), targets


def graph_inputs(cache, basis, meta):
    require(meta["num_nodes_by_type"] == COUNTS and meta["type_order"] == list(COUNTS),
            "Incorrect entity partition sizes or ordering")
    n = sum(COUNTS.values())
    types = mapped(cache / "full/type.npy")
    x = mapped(cache / "full/x.npy")
    require(types.shape == (n,) and x.shape == (n, 128), "Unexpected full entity/feature dimensions")
    offset = 0
    for idx, (name, count) in enumerate(COUNTS.items()):
        require(meta["offsets"][name] == offset and np.all(types[offset:offset+count] == idx),
                f"Incorrect contiguous IDs for {name}")
        offset += count
    require(sum(values["raw_edges"] for values in meta["relations"].values()) == 21111007
            and len(meta["relations"]) == 4, "Missing MAG relations")
    diag = read(basis / "diagnostics.json")
    view = meta["views"]["full"]
    e, u = (mapped(basis / f"{name}.npy") for name in ("e", "u"))
    require(diag["nodes"] == view["nodes"] == n and diag["adjacency_nnz"] == view["nnz"] and
            diag["isolated_nodes"] == view["isolated"], "Graph and spectrum diagnostics disagree")
    require(u.shape == (n, diag["rank"]) and e.shape == (diag["rank"],) and
            np.array_equal(e, diag["eigenvalues"]), "Incorrect retained spectrum or basis dimensions")
    residuals = np.array(diag["residuals"])
    require(residuals.shape == e.shape and np.isfinite(residuals).all() and np.all(residuals >= 0)
            and float(residuals.max()) == diag["max_residual"] and 0 <= diag["gram_error_2norm"] < 1e-4,
            "Invalid retained-spectrum diagnostics")
    identity = dict(metadata_sha256=sha(cache / "metadata.json"), x_sha256=sha(cache / "full/x.npy"),
                    adj_sha256=sha(cache / "full/adj.npz"), e_sha256=sha(basis / "e.npy"),
                    u_sha256=sha(basis / "u.npy"), view="full", nodes=n, rank=len(e), split="time",
                    train_count=SPLITS["train"][0], valid_count=SPLITS["valid"][0])
    require(all(diag[k] == identity[k] for k in ("adj_sha256", "e_sha256", "u_sha256")),
            "Frozen spectrum/adjacency file hash mismatch")
    return dict(node_counts=COUNTS, offsets=meta["offsets"], graph=view, relations=meta["relations"],
                basis_diagnostics=diag, inputs=identity)


def curve(path):
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                item = {k: (int(v) if k in ("epoch", "optimizer_steps", "valid_hits", "valid_count")
                            or k.endswith("_bytes") else float(v)) for k, v in row.items() if v}
                step = len(rows) + 1
                require(item["epoch"] == item["optimizer_steps"] == step, f"Invalid step sequence at {path}")
                require(all(math.isfinite(v) for v in item.values()) and item["train_loss"] >= 0
                        and item["valid_loss"] >= 0, f"Invalid epoch metrics at {path}")
                hits, count = item["valid_hits"], item["valid_count"]
                require(count == SPLITS["valid"][0] and 0 <= hits <= count and
                        math.isclose(item["valid_accuracy"], hits / count, abs_tol=1e-12),
                        f"Invalid validation hit count at {path}")
                require(item["seconds"] > 0 and (not rows or item["elapsed_seconds"] > rows[-1]["elapsed_seconds"]),
                        f"Invalid epoch timing at {path}")
                rows.append(item)
    return rows


def audit_candidate(stage, entry, inputs):
    name = entry["name"]
    require(Path(name).name == name, "Unsafe or invalid run name")
    folder = stage / "runs" / name
    log = stage / "logs" / (name + ".log")
    require(entry == read(stage / "logs" / (name + ".exit.json")), f"Mismatched exit record for {name}")
    cfg = read(folder / "config.json") if (folder / "config.json").exists() else {}
    cmd = entry["cmd"]
    for flag, value in (("--width", entry["width"]), ("--depth", entry["depth"]),
                        ("--device", "npu:" + str(entry["chip"])), ("--view", "full")):
        require(cmd[cmd.index(flag) + 1] == str(value), f"Launch command conflicts with {entry}")
    if cfg:
        require((cfg["width"], cfg["depth"], cfg["view"]) == (entry["width"], entry["depth"], "full"),
                f"Configuration differs from launched job {name}")
    epochs = curve(folder / "epochs.csv")
    grad_path = folder / "first_step_gradients.json"
    grads = read(grad_path) if grad_path.exists() else {}
    require(all(math.isfinite(value) and value >= 0 for value in grads.values()), f"Invalid gradients in {name}")
    detail = dict(config=cfg, launch=entry, epochs=epochs, first_step_gradients=grads, log_sha256=sha(log))
    row = dict(name=name, width=entry["width"], depth=entry["depth"], chip=entry["chip"], exit_code=entry["code"],
               status="completed", optimizer_steps=len(epochs), best_epoch=None, validation_hits=None,
               validation_count=None, validation_accuracy=None, training_seconds=None,
               spectral_gradient=grads.get(SPECTRAL_PARAM), peak_allocated_bytes=None, peak_reserved_bytes=None,
               process_peak_rss_bytes=None, selected=False, test_hits=None, test_count=None, test_accuracy=None)
    if epochs:
        row["training_seconds"] = epochs[-1]["elapsed_seconds"]
        for key in ("peak_allocated_bytes", "peak_reserved_bytes", "process_peak_rss_bytes"):
            row[key] = max((r[key] for r in epochs if key in r), default=None)
    if entry["code"] != 0:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        matches = [line for line in lines if OOM.search(line)]
        row["status"] = "oom" if matches else "failed"
        detail["failure_excerpt"] = (matches[-1] if matches else "\n".join(lines[-10:]))[-3000:]
        return row, detail
    lock, result = read(folder / "lock.json"), read(folder / "result.json")
    observed_inputs = read(folder / "inputs.json")
    require(all(observed_inputs.get(k) == v for k, v in inputs.items()), f"Frozen inputs differ for {name}")
    require(cfg and epochs and SPECTRAL_PARAM in grads, f"Missing training evidence in {name}")
    best = max(epochs, key=lambda r: r["valid_hits"])
    valid_hits, valid_count, best_epoch = best["valid_hits"], best["valid_count"], best["epoch"]
    require(best_epoch == lock["epoch"] == result["epoch_best"] == entry["best_epoch"]
            and valid_hits == lock["validation_hits"] == result["validation_hits"] == entry["validation_hits"]
            and valid_count == lock["validation_count"] == result["validation_count"] == entry["validation_count"],
            f"Validation lock does not match earliest maximum in {name}")
    require(result["optimizer_steps"] == len(epochs) <= cfg["epochs"] and
            math.isclose(result["validation"], valid_hits / valid_count, abs_tol=1e-12) and
            result["device"] == f"npu:{entry['chip']}", f"Training summary mismatch for {name}")
    require(lock["checkpoint_sha256"] == entry["checkpoint_sha256"] == sha(folder / "best.pt") and
            lock["inputs_sha256"] == sha(folder / "inputs.json"), f"Training lock hash mismatch in {name}")
    for key in ("peak_allocated_bytes", "peak_reserved_bytes", "process_peak_rss_bytes"):
        require(row[key] is not None and row[key] > 0 and row[key] == result[key],
                f"Missing or inconsistent {key} in {name}")
    require(row["peak_allocated_bytes"] <= row["peak_reserved_bytes"], f"Invalid memory peaks in {name}")
    detail.update(lock=lock, result=result, inputs=observed_inputs,
                  nonzero_first_step_frequency_gradient=grads[SPECTRAL_PARAM] > 0)
    row.update(best_epoch=best_epoch, validation_hits=valid_hits, validation_count=valid_count,
               validation_accuracy=valid_hits / valid_count)
    return row, detail


def audit_test(stage, selected, targets, test_partition):
    folder = stage / "runs" / selected["name"]
    record = read(folder / "test.json")
    rc = read(stage / "logs/official_test.exit.json")
    require(rc == dict(code=0, winner=selected["name"]), "Locked test did not complete")
    pred_path = folder / "test_predictions.npy"
    pred = mapped(pred_path)
    y = targets["test"]
    require(pred.shape == y.shape and pred.dtype.kind in "iu" and pred.min() >= 0 and pred.max() < 349,
            "Invalid saved test predictions")
    hits, count = int(np.count_nonzero(pred == y)), len(y)
    require((record["split"], record["hits"], record["count"]) == ("test", hits, count) and
            math.isclose(record["accuracy"], hits/count, abs_tol=1e-12) and record["test_inputs"] == test_partition,
            "Official test result differs from raw OGB targets or time split")
    require(record["predictions_sha256"] == sha(pred_path) and
            record["checkpoint_sha256"] == sha(folder / "best.pt") and record["epoch"] == selected["best_epoch"],
            "Frozen test prediction or checkpoint mismatch")
    replay = record["validation_replay"]
    require((replay["hits"], replay["count"]) == (selected["validation_hits"], selected["validation_count"])
            and math.isclose(replay["accuracy"], replay["hits"]/replay["count"], abs_tol=1e-12),
            "Locked validation replay differs from recorded validation winner")
    return dict(result=record, raw_zip_hits=hits, raw_zip_count=count, raw_zip_accuracy=hits/count)


def audit(stage, source, cache, basis, out):
    meta = read(cache / "metadata.json")
    official, targets = official_partitions(source, cache, meta)
    graph = graph_inputs(cache, basis, meta)
    profiles = {name: read(stage / (name + ".resources.json")) for name in ("prepare", "basis")}
    require(all(r["code"] == 0 and r["seconds"] > 0 and r["peak_rss_bytes"] > 0 for r in profiles.values()),
            "Incomplete preprocessing or spectrum resource record")
    selection = read(stage / "selection.json")
    candidates = selection["candidates"]
    require(len(candidates) >= 2 and len({e["name"] for e in candidates}) == len(candidates),
            "Expected the two independent MAG scale trials")
    require({(64, 2), (128, 3)} <= {(e["width"], e["depth"]) for e in candidates},
            "Missing requested width/depth trials")
    rows, details = [], {}
    for entry in candidates:
        row, detail = audit_candidate(stage, entry, graph["inputs"])
        rows.append(row)
        details[row["name"]] = detail
    successful = [r for r in rows if r["exit_code"] == 0]
    require(successful, "No complete candidates")
    selected = min(successful, key=lambda r: (-r["validation_hits"], r["width"]))
    require(selection["winner"] == selected["name"], "Cross-model validation selection mismatch")
    test = audit_test(stage, selected, targets, official["partitions"]["test"])
    selected.update(selected=True, test_hits=test["raw_zip_hits"], test_count=test["raw_zip_count"],
                    test_accuracy=test["raw_zip_accuracy"])
    for r in rows:
        if not r["selected"]:
            folder = stage / "runs" / r["name"]
            require(not any((folder / file).exists() for file in ("test.json", "test_predictions.npy")),
                    f"Unexpected test output for nonselected {r['name']}")
    evidence = dict(official_dataset=official, graph=graph, preprocessing_resources=profiles, selection=selection,
                    runs=details, test=test, validation_evidence="Compared raw validation IDs and labels with cache; "
                    "checked each epoch, per-run lock, winner selection and on-device validation replay. "
                    "Independently recomputed test hits from ordered predictions and raw ZIP targets.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mag-audit-", dir=out) as tmp:
        files = Path(tmp)
        (files / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (files / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in ("evidence.json", "runs.csv"):
            (files / name).replace(out / name)
    print(f"Verified {selected['name']}: {test['raw_zip_hits']}/{test['raw_zip_count']} official test hits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."), help="Root containing runs, logs and selection.json")
    p.add_argument("--source", type=Path, help="Official mag.zip (default: STAGE/mag.zip)")
    p.add_argument("--cache", type=Path, help="Prepared cache (default: STAGE/cache)")
    p.add_argument("--basis", type=Path, help="Full-graph basis (default: STAGE/basis_full)")
    p.add_argument("--out", type=Path, help="Evidence destination (default: STAGE/delivery)")
    a = p.parse_args()
    audit(a.stage, a.source or a.stage / "mag.zip", a.cache or a.stage / "cache",
          a.basis or a.stage / "basis_full", a.out or a.stage / "delivery")
