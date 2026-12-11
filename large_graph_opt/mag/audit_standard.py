"""CPU audit of the separately fixed train-standardized full-entity MAG run."""

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from audit import (COUNTS, SPECTRAL_PARAM, SPLITS, curve, graph_inputs, mapped,
                   official_partitions, read, require, sha)


RUN = "standard_w128_l3_s42"
BLOCK = 8192


def standardized_features(raw, transformed, fit_ids, mean, std):
    """Recompute fitted moments in two independent float64 passes over official training IDs."""
    n, dim = raw.shape
    require(transformed.shape == (n, dim) and raw.dtype == transformed.dtype == np.float32,
            "Unexpected input/standardized feature dimensions or dtype")
    require(mean.shape == std.shape == (dim,) and mean.dtype == std.dtype == np.float32,
            "Unexpected saved column moments")
    count = len(fit_ids)
    require(count > 1, "Insufficient rows for sample standard deviation")
    total = np.zeros(dim, dtype=np.float64)
    for start in range(0, count, BLOCK):
        total += raw[fit_ids[start:start+BLOCK]].sum(0, dtype=np.float64)
    reference_mean = total / count
    centered_squares = np.zeros(dim, dtype=np.float64)
    for start in range(0, count, BLOCK):
        centered = raw[fit_ids[start:start+BLOCK]].astype(np.float64)
        centered -= reference_mean
        centered_squares += np.einsum("ij,ij->j", centered, centered)
    reference_std = np.maximum(np.sqrt(centered_squares / (count - 1)), 1e-6)
    mean_error = np.abs(mean - reference_mean)
    std_error = np.abs(std - reference_std)
    # A different float64 summation order may place a near-midpoint in an adjacent fp32 bin.
    for actual, expected, name in ((mean, reference_mean, "mean"), (std, reference_std, "std")):
        require(np.all(np.isfinite(actual)) and np.allclose(actual, expected.astype(np.float32),
                rtol=2*np.finfo(np.float32).eps, atol=1e-12), f"Saved train-only {name} differs")
    max_error = 0.
    for start in range(0, n, BLOCK):
        section = slice(start, start+BLOCK)
        expected = (raw[section] - mean) / std
        actual = transformed[section]
        require(np.isfinite(actual).all() and np.isfinite(expected).all(),
                f"Nonfinite standardized entity feature at row block {start}")
        error = float(np.max(np.abs(expected - actual)))
        max_error = max(max_error, error)
        require(np.allclose(actual, expected, rtol=2*np.finfo(np.float32).eps, atol=1e-7),
                f"Wrong standardization in entity rows starting at {start}")
    return dict(fit_partition="official train paper IDs", count=count, ddof=1, std_floor=1e-6,
                feature_columns=dim, transformed_entity_rows=n, max_mean_error_vs_float64=float(mean_error.max()),
                max_std_error_vs_float64=float(std_error.max()), max_transformed_error=max_error)


def common_partitions(cache, standardized, raw_meta, new_meta):
    for field in ("dataset", "release", "split", "splits", "num_classes", "feature_width", "num_nodes_by_type",
                  "type_order", "offsets", "relations", "views", "source_zip_sha256"):
        require(raw_meta[field] == new_meta[field], f"Standardization changed {field}")
    for name in SPLITS:
        for key, file in (("ids_sha256", name + ".npy"), ("labels_sha256", "y_" + name + ".npy")):
            require(sha(standardized / file) == new_meta["splits"][name][key],
                    f"Standardized experiment differs from official {file}")
    require(sha(cache / "full/adj.npz") == sha(standardized / "full/adj.npz"),
            "Standardized experiment changed the full graph topology")


def verify_launch(stage, action):
    stem = RUN if action == "train" else "standard_test"
    log = stage / "logs" / (stem + ".log")
    exit_record = read(stage / "logs" / (stem + ".exit.json"))
    cmd = exit_record["cmd"]
    flags = {"--device": "npu:2", "--out": "runs/" + RUN, "--basis": "basis_full", "--data": "cache_standard"}
    if action == "train":
        flags.update({"--seed": "42", "--width": "128", "--depth": "3", "--view": "full",
                      "--epochs": "80", "--patience": "15"})
    require(exit_record["code"] == 0 and exit_record["chip"] == 2 and
            cmd[cmd.index("large_graph_opt/mag/train.py") + 1] == action and
            all(cmd[cmd.index(k) + 1] == v for k, v in flags.items()), f"Unexpected {action} launch")
    records = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    header = next((r for r in records if r.get("action") == action), {})
    require((header.get("device"), header.get("nodes"), header.get("input_width"), header.get("view"),
             header.get("seed"), header.get("width"), header.get("depth")) ==
            ("npu:2", sum(COUNTS.values()), 128, "full", 42, 128, 3), f"Invalid {action} runtime configuration")
    return dict(exit=exit_record, log_sha256=sha(log), header=header), records


def checked_fit(stage, folder, inputs, selection):
    evidence, log_rows = verify_launch(stage, "train")
    cfg = read(folder / "config.json")
    require(all(evidence["header"].get(key) == value for key, value in cfg.items()), "Config/launch mismatch")
    require((cfg["seed"], cfg["width"], cfg["depth"], cfg["epochs"], cfg["patience"]) == (42, 128, 3, 80, 15),
            "Unexpected standardized fit settings")
    frozen, result = read(folder / "lock.json"), read(folder / "result.json")
    stored_inputs = read(folder / "inputs.json")
    require(all(stored_inputs.get(k) == v for k, v in inputs.items()), "Standardized frozen inputs differ")
    require(stored_inputs["train_source_sha256"] == sha(stage / "large_graph_opt/mag/train.py"),
            "Frozen trainer differs from archived trainer")
    require(frozen["checkpoint_sha256"] == sha(folder / "best.pt") and
            frozen["inputs_sha256"] == sha(folder / "inputs.json"), "Standardized training lock hash mismatch")
    require(selection == dict(name=RUN, criterion="prespecified configuration", **frozen),
            "Prespecified run selection differs from training lock")
    rows = curve(folder / "epochs.csv")
    require(rows and len(rows) == result["optimizer_steps"] <= cfg["epochs"], "Incomplete standard training")
    best = max(rows, key=lambda r: r["valid_hits"])
    require(best["epoch"] == frozen["epoch"] == result["epoch_best"] and
            best["valid_hits"] == frozen["validation_hits"] == result["validation_hits"] and
            best["valid_count"] == frozen["validation_count"] == result["validation_count"] and
            math.isclose(result["validation"], best["valid_accuracy"], rel_tol=0, abs_tol=1e-12),
            "Standardized checkpoint differs from earliest best validation epoch")
    for key in ("peak_allocated_bytes", "peak_reserved_bytes", "process_peak_rss_bytes"):
        require(result[key] == max(r[key] for r in rows) > 0, f"Invalid device/host resource record {key}")
    require(result["peak_allocated_bytes"] <= result["peak_reserved_bytes"] and result["device"] == "npu:2"
            and result in log_rows, "Logged training result/peak mismatch")
    grads = read(folder / "first_step_gradients.json")
    require(SPECTRAL_PARAM in grads and all(math.isfinite(v) and v >= 0 for v in grads.values()),
            "Invalid standardized gradient evidence")
    evidence.update(configuration=cfg, inputs=stored_inputs, lock=frozen, result=result,
                    first_step_gradients=grads, epochs=rows)
    return evidence


def checked_test(stage, folder, row, partition, labels):
    evidence, logs = verify_launch(stage, "test")
    pred_path = folder / "test_predictions.npy"
    pred = mapped(pred_path)
    require(pred.shape == labels.shape and pred.dtype.kind in "iu" and pred.min() >= 0 and pred.max() < 349,
            "Invalid saved standardized-run predictions")
    hits, count = int(np.count_nonzero(pred == labels)), len(labels)
    report = read(folder / "test.json")
    require((report["split"], report["hits"], report["count"]) == ("test", hits, count)
            and math.isclose(report["accuracy"], hits / count, rel_tol=0, abs_tol=1e-12)
            and report["test_inputs"] == partition, "Raw official targets contradict recorded test result")
    require(report["predictions_sha256"] == sha(pred_path) and
            report["checkpoint_sha256"] == sha(folder / "best.pt") and report["epoch"] == row["epoch_best"]
            and report in logs,
            "Incorrect standardized test checkpoint or prediction fingerprint")
    replay = report["validation_replay"]
    require((replay["hits"], replay["count"]) == (row["validation_hits"], row["validation_count"]) and
            math.isclose(replay["accuracy"], replay["hits"] / replay["count"], rel_tol=0, abs_tol=1e-12),
            "Standardized validation replay mismatch")
    return dict(**evidence, raw_zip_hits=hits, raw_zip_count=count, raw_zip_accuracy=hits / count, result=report)


def audit(stage):
    cache, standard, basis = stage / "cache", stage / "cache_standard", stage / "basis_full"
    raw_meta, new_meta = read(cache / "metadata.json"), read(standard / "metadata.json")
    official, targets = official_partitions(stage / "mag.zip", cache, raw_meta)
    common_partitions(cache, standard, raw_meta, new_meta)
    graph = graph_inputs(cache, basis, raw_meta)
    mean_path, std_path = (standard / "stats" / f"{name}.npy" for name in ("mean", "std"))
    stats = standardized_features(mapped(cache / "full/x.npy"), mapped(standard / "full/x.npy"),
                                  mapped(standard / "train.npy"), mapped(mean_path), mapped(std_path))
    require(stats["transformed_entity_rows"] == sum(COUNTS.values()), "Incomplete all-entity transform")
    info, verification = new_meta["standardization"], read(standard / "stats/verify.json")
    stats.update(mean_sha256=sha(mean_path), std_sha256=sha(std_path),
                 producer_check=verification, input_x_sha256=graph["inputs"]["x_sha256"])
    inputs = dict(graph["inputs"], metadata_sha256=sha(standard / "metadata.json"),
                  x_sha256=sha(standard / "full/x.npy"))
    require(all(verification.get(k) == v for k, v in info.items()) and verification["sampled_values_bitwise_equal"]
            and (info["view"], info["fit_count"], info["apply_count"], info["ddof"], info["minimum_std"]) ==
            ("full", SPLITS["train"][0], sum(COUNTS.values()), 1, 1e-6), "Inconsistent fitted-statistics metadata")
    require(info["source_sha256"] == {"metadata.json": graph["inputs"]["metadata_sha256"],
            "train.npy": official["partitions"]["train"]["ids_sha256"], "full/x.npy": graph["inputs"]["x_sha256"]}
            and info["output_sha256"] == {"stats/mean.npy": stats["mean_sha256"], "stats/std.npy": stats["std_sha256"],
            "full/x.npy": inputs["x_sha256"]}, "Incorrect standardization input/output fingerprints")
    folder = stage / "runs" / RUN
    selection = read(stage / "standard-selection.json")
    evidence = checked_fit(stage, folder, inputs, selection)
    test = checked_test(stage, folder, evidence["result"], official["partitions"]["test"], targets["test"])
    output = dict(run=RUN, dataset=official, standardization=stats, graph=graph["graph"], split=official["partitions"],
                  selection=selection, training=evidence, test=test)
    dest = stage / "delivery"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audit-standard-", dir=dest) as tmp:
        path = Path(tmp) / "standard.json"
        path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(dest / "standard.json")
    print(f"Verified standardization on {stats['transformed_entity_rows']} entities, "
          f"{test['raw_zip_hits']}/{test['raw_zip_count']} official test hits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."))
    audit(p.parse_args().stage)
