"""Append all 349 cross-fitted venue probabilities as three Hellinger-coordinate tokens."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .features import blocks, sha
else:
    from features import blocks, sha


CLASSES = 349
WIDTH = 128
NAMES = ("class_000_127", "class_128_255", "class_256_348")


def encode(prior, out, row_block):
    tokens = [np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=np.float16,
                                        shape=(len(prior), WIDTH)) for name in NAMES]
    scale = np.float32(np.sqrt(CLASSES))
    for sl in blocks(len(prior), row_block):
        values = prior[sl].astype(np.float32)
        sums = values.sum(axis=1)
        if (not np.isfinite(values).all() or np.any(values < 0)
                or np.any((sums != 0) & (np.abs(sums - 1) > .001))):
            raise ValueError(f"Expected finite nonnegative prior rows with zero or unit mass at {sl}")
        np.sqrt(values, out=values)
        values *= scale
        for i, token in enumerate(tokens):
            part = values[:, i * WIDTH:(i + 1) * WIDTH]
            token[sl, :part.shape[1]] = part
            if part.shape[1] < WIDTH:
                token[sl, part.shape[1]:] = 0
    for token in tokens:
        token.flush()


def build(base, labels, out, row_block):
    base_path, label_path = base / "metadata.json", labels / "metadata.json"
    meta = json.loads(base_path.read_text(encoding="utf-8"))
    source = json.loads(label_path.read_text(encoding="utf-8"))
    label_hash = sha(label_path)
    if (meta["supervision"]["labels_metadata_sha256"] != label_hash
            or (source["classes"], source["feature_width"], meta["feature_width"]) != (CLASSES, WIDTH, WIDTH)
            or (source["dataset"], source["release"], source["split"]) != ("ogbn-mag", 2, "time")
            or meta["rows"] != source["rows"] or source["label_files_opened"] != ["y_train.npy"]
            or meta["supervision"]["train_labels_sha256"] != source["input_sha256"]["y_train.npy"]
            or any(meta["input_sha256"][k] != source["input_sha256"][k] for k in ("metadata.json", "train.npy"))):
        raise ValueError("Base features and cross-fitted label bank do not share training provenance")
    folds = source["folds"]
    if (len(folds) != 6 or {str(f["fold"]) for f in folds} != {"0", "1", "2", "3", "4", "nontrain"}
            or any(f["source_target_intersection"] != 0 for f in folds)
            or sum(f["targets"] for f in folds) != meta["rows"]):
        raise ValueError("Expected five disjoint training folds plus the nontraining targets")
    reserved = {"metadata.json", *(name + ".npy" for name in NAMES)}
    if set(NAMES).intersection(meta["tokens"]) or reserved.intersection(meta["sha256"]):
        raise ValueError("Class tokens already exist in the base bank")
    prior_path = labels / "prior.npy"
    prior_hash = sha(prior_path)
    if prior_hash != source["sha256"]["prior.npy"]:
        raise ValueError("Prior differs from its recorded SHA-256")
    prior = np.load(prior_path, mmap_mode="r", allow_pickle=False)
    if prior.shape != (meta["rows"], CLASSES) or prior.dtype != np.float16:
        raise ValueError("Expected a paper-by-349 FP16 prior")
    for name, recorded in meta["sha256"].items():
        if Path(name).name != name or sha(base / name) != recorded:
            raise ValueError(f"Invalid feature bank member {name}")
        os.link(base / name, out / name)
    encode(prior, out, row_block)
    for name in NAMES:
        meta["tokens"].append(name)
        filename = name + ".npy"
        meta["sha256"][filename] = sha(out / filename)
    meta["class_tokens"] = dict(tokens=list(NAMES), classes=CLASSES, padding_columns=3 * WIDTH - CLASSES,
                                class_offsets=[0, 128, 256], encoding="sqrt(prior) * sqrt(349)",
                                fit="fixed scaling without fitted statistics", storage_dtype="float16",
                                base_metadata_sha256=sha(base_path), labels_metadata_sha256=label_hash,
                                prior_sha256=prior_hash, train_labels_sha256=source["input_sha256"]["y_train.npy"],
                                fold_assignment_sha256=source["sha256"]["folds.npy"], builder_sha256=sha(Path(__file__)))
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "labels", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--row-block", type=int, default=8192)
    args = p.parse_args()
    base, labels = [directory.resolve(strict=True) for directory in (args.base, args.labels)]
    out = args.out.resolve()
    if out.exists() or base in out.parents or labels in out.parents or args.row_block < 1:
        p.error("Use a fresh output directory outside the source banks and a positive row block")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=out.name + "-", dir=out.parent) as tmp:
        stage = Path(tmp) / "bank"
        stage.mkdir()
        build(base, labels, stage, args.row_block)
        stage.rename(out)
    print("Published", out, flush=True)


if __name__ == "__main__":
    main()
