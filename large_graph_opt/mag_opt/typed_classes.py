"""Append cross-fitted, class-preserving MAG label distributions for four relation paths."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from large_graph_opt.mag.prepare import NODE_COUNTS, RELATIONS, Source, relation_matrix, sha256
from large_graph_opt.mag_opt.supervision import CLASSES, SEED, TOKENS, WIDTH, assign_folds, encode_labels, read_json


class ClassBlocks:
    def __init__(self, out, prefix, n):
        self.names = [f"class_{prefix}_{i}" for i in range((CLASSES + WIDTH - 1) // WIDTH)]
        self.arrays = [np.lib.format.open_memmap(out / (name + ".npy"), mode="w+",
                                                 dtype=np.float16, shape=(n, WIDTH)) for name in self.names]

    def __setitem__(self, rows, values):
        if values.shape != (len(rows), CLASSES) or not np.isfinite(values).all():
            raise ValueError("Invalid encoded class distribution")
        for i, dest in enumerate(self.arrays):
            part = values[:, i * WIDTH:(i + 1) * WIDTH]
            dest[rows, :part.shape[1]] = part
            if part.shape[1] < WIDTH:
                dest[rows, part.shape[1]:] = 0


class PriorCheck:
    def __init__(self, reference):
        self.reference = reference
        self.seen = np.zeros(len(reference), dtype=bool)

    def __setitem__(self, rows, values):
        if self.seen[rows].any() or not np.array_equal(values.astype(np.float16), self.reference[rows]):
            raise ValueError("Recomputed prior differs from the label bank, or rows were processed twice")
        self.seen[rows] = True


def operators(archive, train):
    with ExitStack() as stack:
        src = Source(archive, stack)
        ids = src.read("split/time/paper/train.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
        if not np.array_equal(train, ids):
            raise ValueError("Training indices differ from the source ZIP ordering")

        def edge(triplet):
            return relation_matrix(src, triplet, RELATIONS[triplet],
                                   (NODE_COUNTS[triplet[0]], NODE_COUNTS[triplet[2]]))

        cite = edge(("paper", "cites", "paper"))
        writes = edge(("author", "writes", "paper"))
        topic = edge(("paper", "has_topic", "field_of_study"))
    return [(cite.T.tocsr(), None), (cite, None),
            (writes.T.tocsr(), writes), (topic, topic.T.tocsr())]


def build(args, out):
    original = read_json(args.cache / "metadata.json")
    ref = read_json(args.labels / "metadata.json")
    base = read_json(args.base / "metadata.json")
    source = {name: sha256(args.cache / name) for name in ("metadata.json", "train.npy", "y_train.npy")}
    split = original["splits"]["train"]
    archive_sha = sha256(args.zip)
    reference_sha = sha256(args.labels / "metadata.json")
    if ((original["dataset"], original["release"], original["split"], original["num_classes"])
            != ("ogbn-mag", 2, "time", CLASSES) or original["num_nodes_by_type"] != NODE_COUNTS
            or original.get("source_zip_sha256") not in (None, archive_sha) or ref["archive_sha256"] != archive_sha
            or ref["input_sha256"] != source or ref["label_files_opened"] != ["y_train.npy"]
            or ref["tokens"] != list(TOKENS) or ref["fold_seed"] != SEED
            or source["train.npy"] != split["ids_sha256"] or source["y_train.npy"] != split["labels_sha256"]
            or any(base["input_sha256"][k] != source[k] for k in ("metadata.json", "train.npy"))
            or base["supervision"]["labels_metadata_sha256"] != reference_sha):
        raise ValueError("Incompatible MAG source, time split, label bank or base feature cache")
    n = NODE_COUNTS["paper"]
    train, labels = (np.load(args.cache / name, allow_pickle=False) for name in ("train.npy", "y_train.npy"))
    folds = assign_folds(train, n)
    if (base["rows"] != n or base["feature_width"] != WIDTH or len(train) != split["count"]
            or labels.shape != train.shape or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= CLASSES):
        raise ValueError("Invalid training targets or base cache dimensions")
    for name in ("prior.npy", "folds.npy"):
        if sha256(args.labels / name) != ref["sha256"][name]:
            raise ValueError(f"Corrupt reference {name}")
    if not np.array_equal(folds, np.load(args.labels / "folds.npy", mmap_mode="r", allow_pickle=False)):
        raise ValueError("Reference fold assignments differ")
    ref_prior = np.load(args.labels / "prior.npy", mmap_mode="r", allow_pickle=False)
    if ref_prior.shape != (n, CLASSES) or ref_prior.dtype != np.float16:
        raise ValueError("Invalid reference prior")

    paths = operators(args.zip, train)
    channels = {name: ClassBlocks(out, name.removeprefix("lp_"), n) for name in TOKENS}
    new_names = [name for path in channels.values() for name in path.names]
    if set(new_names).intersection(base["tokens"]):
        raise ValueError("Base already contains class-preserving tokens")
    prior = PriorCheck(ref_prior)
    projection = sparse.eye(CLASSES, dtype=np.float32, format="csr") * np.float32(np.sqrt(CLASSES))
    audit = encode_labels(train, labels, folds, paths, projection, channels, prior, args.row_block)
    if audit != ref["folds"] or not prior.seen.all():
        raise ValueError("Fold-level provenance or prior coverage differs")
    for channel in channels.values():
        for block in channel.arrays:
            block.flush()
    for name, digest in base["sha256"].items():
        if Path(name).name != name or sha256(args.base / name) != digest:
            raise ValueError(f"Invalid base cache member {name}")
        try:
            os.link(args.base / name, out / name)
        except OSError:
            shutil.copyfile(args.base / name, out / name)
    base["tokens"].extend(new_names)
    for name in new_names:
        base["sha256"][name + ".npy"] = sha256(out / (name + ".npy"))
    base["typed_classes"] = dict(tokens=new_names, encoding="sqrt(349 * p), contiguous venue IDs by chunk",
                                 class_ranges=[[0, 128], [128, 256], [256, 349]], final_padding=35,
                                 label_files_opened=["y_train.npy"], fold_seed=SEED, folds=audit,
                                 prior_verified_rows=int(prior.seen.sum()), prior_sha256=ref["sha256"]["prior.npy"],
                                 labels_metadata_sha256=reference_sha, archive_sha256=archive_sha,
                                 source_sha256=source, base_metadata_sha256=sha256(args.base / "metadata.json"))
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "cache", "zip", "labels", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--row-block", type=int, default=4096)
    args = parser.parse_args()
    out = args.out.resolve()
    inputs = [p.resolve(strict=True) for p in (args.base, args.cache, args.zip, args.labels)]
    if out.exists() or any(p in out.parents for p in inputs) or args.row_block < 1:
        parser.error("Use a fresh output directory outside the source banks and a positive row block")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=out.name + "-", dir=out.parent) as temp:
        stage = Path(temp) / "bank"
        stage.mkdir()
        meta = build(args, stage)
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print("Published", out, flush=True)


if __name__ == "__main__":
    main()
