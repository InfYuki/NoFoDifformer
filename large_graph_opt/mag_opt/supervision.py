"""Build MAG relation features from cross-fitted official training labels, or attach them to a feature bank."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

from large_graph_opt.mag.prepare import NODE_COUNTS, RELATIONS, Source, relation_matrix, sha256


TOKENS = ("lp_cite_in", "lp_cite_out", "lp_pap", "lp_pfp")
FOLDS = 5
SEED = 42839
CLASSES = 349
WIDTH = 128


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def assign_folds(train, n):
    """Balanced target folds determined only by paper IDs and a fixed seed."""
    if (train.ndim != 1 or train.dtype.kind not in "iu" or len(train) < FOLDS
            or train.min() < 0 or train.max() >= n or len(np.unique(train)) != len(train)):
        raise ValueError("Invalid official training paper indices")
    shuffled = np.random.default_rng(SEED).permutation(np.sort(train))
    folds = np.full(n, -1, np.int8)
    folds[shuffled] = np.arange(len(shuffled)) % FOLDS
    return folds


def probability_rows(counts):
    """Normalize each nonempty sparse row, leaving missing evidence exactly zero."""
    totals = np.asarray(counts.sum(axis=1)).ravel()
    inverse = np.divide(1., totals, out=np.zeros_like(totals), where=totals > 0)
    counts.data *= np.repeat(inverse, np.diff(counts.indptr))
    return counts


def encode_labels(train, labels, folds, operators, projection, tokens, prior, block):
    """Source exclusion takes place before the first hop of every metapath."""
    n = len(folds)
    classes = projection.shape[0]
    # Operators map destination rows to neighbors. For PAP/PFP the second
    # matrix maps author/field rows to their incident papers.
    audit = []
    for fold in (*range(FOLDS), -1):
        target = np.flatnonzero(folds == fold)
        source_mask = folds[train] != fold if fold >= 0 else np.ones(len(train), dtype=bool)
        source = train[source_mask]
        if np.intersect1d(source, target).size or (folds[source] < 0).any():
            raise ValueError("Target overlaps a source, or a source is outside official training")
        source_labels = sparse.csr_matrix(
            (np.ones(len(source), np.float32), (source, labels[source_mask])), shape=(n, classes)
        )
        # An intermediate author/field averages venue labels only for allowed
        # papers. Each labeled author/field subsequently receives equal weight.
        messages = [source_labels if first is None else probability_rows(first @ source_labels)
                    for _, first in operators]
        coverage = {name: 0 for name in TOKENS}
        any_evidence = 0
        for start in range(0, len(target), block):
            rows = target[start:start + block]
            combined = np.zeros((len(rows), classes), dtype=np.float32)
            for name, (last, _), value in zip(TOKENS, operators, messages):
                distribution = probability_rows(last[rows] @ value)
                coverage[name] += int(np.count_nonzero(np.diff(distribution.indptr)))
                dense = distribution.toarray()
                combined += dense
                # Hellinger coordinates with a single seeded N(0,1) codebook.
                # A nonempty distribution thus has expected squared code norm WIDTH.
                tokens[name][rows] = np.sqrt(dense, out=dense) @ projection
            weight = combined.sum(axis=1, keepdims=True)
            any_evidence += int(np.count_nonzero(weight))
            prior[rows] = combined / np.maximum(weight, 1.e-12)
        audit.append(dict(fold="nontrain" if fold == -1 else fold, targets=len(target), sources=len(source),
                          target_id_sha256=array_digest(target), source_id_sha256=array_digest(source),
                          source_target_intersection=0, targets_with_evidence=coverage,
                          targets_with_any_evidence=any_evidence))
        print("Processed target fold", fold, "targets", len(target), flush=True)
    if sum(r["targets"] for r in audit) != n:
        raise ValueError("Target folds failed to partition the paper nodes")
    return audit


def build(cache, archive, out, block):
    metadata = read_json(cache / "metadata.json")
    if ((metadata["dataset"], metadata["release"], metadata["split"], metadata["num_classes"])
            != ("ogbn-mag", 2, "time", CLASSES) or metadata["num_nodes_by_type"] != NODE_COUNTS):
        raise ValueError("Expected the original official MAG v2 time-split data cache")
    inputs = {name: sha256(cache / name) for name in ("metadata.json", "train.npy", "y_train.npy")}
    split = metadata["splits"]["train"]
    if (inputs["train.npy"], inputs["y_train.npy"]) != (split["ids_sha256"], split["labels_sha256"]):
        raise ValueError("Training source identity differs from cache manifest")
    archive_sha = sha256(archive)
    if metadata.get("source_zip_sha256") and archive_sha != metadata["source_zip_sha256"]:
        raise ValueError("Graph archive differs from that used to prepare the data cache")
    train = np.load(cache / "train.npy", allow_pickle=False)
    labels = np.load(cache / "y_train.npy", allow_pickle=False)
    n = NODE_COUNTS["paper"]
    folds = assign_folds(train, n)
    if (len(train) != split["count"] or labels.shape != train.shape or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= CLASSES):
        raise ValueError("Invalid training source labels")
    with ExitStack() as stack:
        src = Source(archive, stack)
        original = src.read("split/time/paper/train.csv.gz", header=None, dtype=np.int64).to_numpy().ravel()
        if not np.array_equal(train, original):
            raise ValueError("Source IDs are not in official MAG training order")

        def edges(triplet):
            shape = (NODE_COUNTS[triplet[0]], NODE_COUNTS[triplet[2]])
            return relation_matrix(src, triplet, RELATIONS[triplet], shape)

        cite = edges(("paper", "cites", "paper"))
        writes = edges(("author", "writes", "paper"))
        topic = edges(("paper", "has_topic", "field_of_study"))
    operators = [(cite.T.tocsr(), None), (cite, None), (writes.T.tocsr(), writes), (topic, topic.T.tocsr())]
    projection = np.random.default_rng(SEED + 1).standard_normal((CLASSES, WIDTH)).astype(np.float32)
    np.save(out / "label_projection.npy", projection)
    np.save(out / "folds.npy", folds)
    def allocate(name, width):
        return np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=np.float16, shape=(n, width))

    tokens = {name: allocate(name, WIDTH) for name in TOKENS}
    prior = allocate("prior", CLASSES)
    audit = encode_labels(train, labels, folds, operators, projection, tokens, prior, block)
    for array in (*tokens.values(), prior):
        array.flush()
    return dict(dataset="ogbn-mag", release=2, split="time", rows=n, feature_width=WIDTH,
                classes=CLASSES, tokens=TOKENS, input_sha256=inputs, archive_sha256=archive_sha,
                raw_zip_members=["split/time/paper/train.csv.gz",
                                 *["raw/relations/" + "___".join(triplet) + "/" + member for triplet in
                                   RELATIONS if triplet[1] != "affiliated_with" for member in
                                   ("num-edge-list.csv.gz", "edge.csv.gz")]],
                label_files_opened=["y_train.npy"], fold_seed=SEED, projection_seed=SEED + 1, folds=audit,
                protocol="Five ID-randomized target folds; all labels of a training target's fold are "
                         "removed before any propagation. Other targets use all official training sources. "
                         "Each labeled author/field distribution has unit mass before averaging at papers.",
                encoding="Square root of each 349-class distribution, multiplied by fixed Gaussian "
                         "349 x 128 projection (seeded independently of all labels), then stored in fp16.",
                prior="prior.npy is [paper,349] fp16, equal average across nonempty path distributions, "
                      "all zero without evidence. Target folds and source rules match the relation tokens.",
                sha256={p.name: sha256(p) for p in sorted(out.iterdir())})


def attach(base, labels, out):
    meta = read_json(base / "metadata.json")
    supervised = read_json(labels / "metadata.json")
    if (meta["rows"] != supervised["rows"] or meta["feature_width"] != supervised["feature_width"]
            or any(meta["input_sha256"][k] != supervised["input_sha256"][k]
                   for k in ("train.npy", "metadata.json")) or list(TOKENS) != supervised["tokens"]
            or set(TOKENS).intersection(meta["tokens"])):
        raise ValueError("Incompatible feature and label banks")
    def link(name, source, digest):
        if Path(name).name != name or sha256(source / name) != digest:
            raise ValueError(f"Invalid bank member {source / name}")
        try:
            os.link(source / name, out / name)
        except OSError:
            shutil.copyfile(source / name, out / name)
    for name, digest in meta["sha256"].items():
        link(name, base, digest)
    for token in TOKENS:
        name = token + ".npy"
        digest = supervised["sha256"][name]
        link(name, labels, digest)
        meta["sha256"][name] = digest
    meta["tokens"] += list(TOKENS)
    meta["supervision"] = dict(tokens=TOKENS, source="official train labels", folds=FOLDS,
                               base_metadata_sha256=sha256(base / "metadata.json"),
                               labels_metadata_sha256=sha256(labels / "metadata.json"),
                               train_labels_sha256=supervised["input_sha256"]["y_train.npy"],
                               protocol=supervised["protocol"], encoding=supervised["encoding"])
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row-block", type=int, default=4096)
    args = parser.parse_args()
    building = args.cache and args.zip and not (args.base or args.labels)
    attaching = args.base and args.labels and not (args.cache or args.zip)
    if not (building or attaching) or args.row_block <= 0:
        parser.error("Use --cache and --zip to build, or --base and --labels to attach")
    out = args.out.resolve()
    inputs = [p.resolve(strict=True) for p in (args.cache, args.zip, args.base, args.labels) if p]
    if out.exists() or any(p in out.parents for p in inputs):
        parser.error("Use a new output directory outside the source banks")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=out.name + "-", dir=out.parent) as temp:
        stage = Path(temp) / "bank"
        stage.mkdir()
        metadata = (build(args.cache, args.zip, stage, args.row_block) if building
                    else attach(args.base, args.labels, stage))
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print("Published", out, flush=True)


if __name__ == "__main__":
    main()
