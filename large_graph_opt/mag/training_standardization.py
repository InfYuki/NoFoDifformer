"""Create a full-entity MAG cache standardized using only official training papers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            value.update(data)
    return value.hexdigest()


def fit(x, train, block):
    # Merge block moments in float64 to avoid cancellation in low-variance columns.
    mean = np.zeros(x.shape[1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    count = 0
    for start in range(0, len(train), block):
        batch = x[train[start:start + block]].astype(np.float64)
        batch_mean = batch.mean(axis=0)
        batch -= batch_mean
        delta = batch_mean - mean
        total = count + len(batch)
        m2 += np.einsum("ij,ij->j", batch, batch) + delta**2 * (count * len(batch) / total)
        mean += delta * (len(batch) / total)
        count = total
    std = np.sqrt(m2 / (count - 1))
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Training feature statistics contain nonfinite values")
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32), int((std < 1e-6).sum())


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(data, out, block):
    started = time.monotonic()
    data, out = data.resolve(strict=True), out.resolve()
    if out.exists() or out == data or data in out.parents or block < 1:
        raise ValueError("Use a fresh output path outside the input cache and a positive row block")
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    if (meta["dataset"], meta["split"], meta["offsets"]["paper"]) != ("ogbn-mag", "time", 0):
        raise ValueError("Expected the official MAG time split with papers first")
    if "standardization" in meta or (data / "stats").exists():
        raise ValueError("Expected a raw cache without an existing standardization")
    train = np.load(data / "train.npy", allow_pickle=False)
    n_paper = meta["num_nodes_by_type"]["paper"]
    if (train.ndim != 1 or train.dtype.kind not in "iu" or train.size < 2 or train.min() < 0
            or train.max() >= n_paper or len(np.unique(train)) != len(train)):
        raise ValueError("Expected distinct official training paper IDs")
    inputs = {p: sha256(data / p) for p in ("metadata.json", "train.npy", "full/x.npy")}
    if len(train) != meta["splits"]["train"]["count"] or inputs["train.npy"] != meta["splits"]["train"]["ids_sha256"]:
        raise ValueError("Training IDs differ from the official split recorded in the cache")
    x = np.load(data / "full/x.npy", mmap_mode="r", allow_pickle=False)
    if (x.dtype != np.float32 or x.ndim != 2 or len(x) != sum(meta["num_nodes_by_type"].values())
            or x.shape[1] != meta["feature_width"]):
        raise ValueError("Entity feature matrix does not match the cache metadata")
    mean, std, clamped = fit(x, train, block)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "cache"
        (stage / "full").mkdir(parents=True)
        (stage / "stats").mkdir()
        for directory, skip in ((Path("."), {"metadata.json", "full"}), (Path("full"), {"x.npy"})):
            for item in (data / directory).iterdir():
                if item.name not in skip:
                    rel = directory / item.name
                    target = os.path.relpath(item, (out / rel).parent)
                    (stage / rel).symlink_to(target, target_is_directory=item.is_dir())
        np.save(stage / "stats/mean.npy", mean, allow_pickle=False)
        np.save(stage / "stats/std.npy", std, allow_pickle=False)
        out_x = np.lib.format.open_memmap(stage / "full/x.npy", mode="w+", dtype=np.float32, shape=x.shape)
        for start in range(0, len(x), block):
            rows = slice(start, start + block)
            values = (x[rows] - mean) / std
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite transformed entity features starting at row {start}")
            out_x[rows] = values
        out_x.flush()
        del out_x
        stats = {p: sha256(stage / p) for p in ("stats/mean.npy", "stats/std.npy", "full/x.npy")}
        # Include entity type boundaries and a deterministic sample of nontraining entities.
        sample = np.unique(np.concatenate((np.linspace(0, len(x) - 1, min(1024, len(x)), dtype=int),
                                           train[:32], list(meta["offsets"].values()))))
        saved = np.load(stage / "full/x.npy", mmap_mode="r", allow_pickle=False)
        expected = (x[sample] - np.load(stage / "stats/mean.npy")) / np.load(stage / "stats/std.npy")
        if not np.array_equal(saved[sample], expected):
            raise ValueError("Saved transformed values failed verification")
        del saved
        info = dict(view="full", fit_rows="official training papers", fit_count=len(train), apply_count=len(x),
                    dtype_fit="float64", dtype_application="float32", ddof=1, minimum_std=1e-6,
                    clamped_columns=clamped, source_sha256=inputs, output_sha256=stats)
        meta["standardization"] = info
        write_json(stage / "metadata.json", meta)
        verify = dict(**info, verified_rows=len(sample), sampled_values_bitwise_equal=True,
                      elapsed_seconds=time.monotonic() - started)
        write_json(stage / "stats/verify.json", verify)
        stage.rename(out)
    print(json.dumps(verify, allow_nan=False), flush=True)
    return verify


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--row-block", type=int, default=16384)
    args = cli.parse_args()
    prepare(args.data, args.out, args.row_block)
