"""Construct fixed, training-fitted paper-attribute views for the original full-graph MAG trainer."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy import sparse

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from large_graph_opt.mag.prepare import aggregate, sha256
from large_graph_opt.mag.training_standardization import fit


CHANNELS = {"raw": ("x",), "cite": ("x", "cite_in", "cite_out"),
            "cite-author": ("x", "cite_in", "cite_out", "pap"),
            "all-relations": ("x", "cite_in", "cite_out", "pap", "paiap", "pfp")}
ENTITY_STEPS = (("author", "paper"), ("institution", "author"), ("field_of_study", "paper"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def blocks(length, size):
    for pos in range(0, length, size):
        yield slice(pos, min(pos + size, length))


def link(source, dest, final):
    """Link an existing immutable artifact without reading its contents."""
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        os.link(source.resolve(strict=True), dest)
    except OSError:
        dest.symlink_to(os.path.relpath(source.absolute(), final.parent))


def normalized(arrays, names, stats, rows):
    return np.concatenate([(arrays[k][rows] - stats[k + "_mean"]) / stats[k + "_std"]
                           for k in names], axis=1)


def paper_transform(args, arrays, train, dest, stats):
    names = CHANNELS[args.mode]
    d = arrays["x"].shape[1]
    for name in names:
        mean, std, _ = fit(arrays[name], train, args.row_block)
        stats[name + "_mean"], stats[name + "_std"] = mean, std
    vectors = None
    if args.projection != "concat":
        projected = names[1:] if args.projection == "raw-plus-pca" else names
        keep = args.width - d if args.projection == "raw-plus-pca" else args.width
        m = len(projected) * d
        covariance = np.zeros((m, m), dtype=np.float64)
        for sl in blocks(len(train), args.row_block):
            z = normalized(arrays, projected, stats, train[sl]).astype(np.float64)
            covariance += z.T @ z
        eig, vec = np.linalg.eigh(covariance / (len(train) - 1))
        vectors = vec[:, -keep:][:, ::-1]
        # Fix the arbitrary sign of each PCA axis so saved coordinates are reproducible.
        peak = np.argmax(np.abs(vectors), axis=0)
        vectors = (vectors * np.sign(vectors[peak, np.arange(keep)])).astype(np.float32)
        stats.update(pca_axes=vectors, pca_eigenvalues=eig[::-1], pca_fraction_retained=np.asarray(
            np.maximum(eig[-keep:], 0).sum() / max(np.maximum(eig, 0).sum(), 1.e-20)))
    for sl in blocks(len(dest), args.row_block):
        if vectors is None:
            x = normalized(arrays, names, stats, sl)
        else:
            x = normalized(arrays, projected, stats, sl) @ vectors
            if args.projection == "raw-plus-pca":
                x = np.concatenate((normalized(arrays, ("x",), stats, sl), x), axis=1)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite paper attributes")
        dest[sl] = x


def type_normalize(values, ids, name, stats, size):
    if len(ids) < 2:
        raise ValueError(f"Too few train-connected {name} entities for sample standardization")
    mean, std, _ = fit(values, ids, size)
    stats[name + "_typed_mean"], stats[name + "_typed_std"] = mean, std
    for sl in blocks(len(values), size):
        x = (values[sl] - mean) / std
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite type-standardized attributes")
        values[sl] = x


def build(args, stage):
    clock = monotonic()
    cache = args.cache
    meta = read(cache / "metadata.json")
    if ((meta["dataset"], meta["release"], meta["split"], meta["offsets"]["paper"]) != ("ogbn-mag", 2, "time", 0)
            or "paper_input" in meta or "standardization" in meta):
        raise ValueError("Expected the unmodified MAG v2 source cache")
    counts = meta["num_nodes_by_type"]
    region = {name: slice(lo, lo + counts[name]) for name, lo in meta["offsets"].items()}
    n, d = counts["paper"], meta["feature_width"]
    names = CHANNELS[args.mode]
    total_width = d * len(names)
    args.width = total_width if args.width is None else args.width
    if (not 0 < args.width <= total_width or args.projection == "concat" and args.width != total_width
            or args.projection == "raw-plus-pca" and not d < args.width <= total_width):
        raise ValueError(f"Invalid {args.projection} width {args.width} for {names} x {d}")
    inputs = {name: sha256(cache / name) for name in ("metadata.json", "train.npy", "full/adj.npz")}
    train = np.load(cache / "train.npy", allow_pickle=False)
    split = meta["splits"]["train"]
    if (inputs["train.npy"] != split["ids_sha256"] or train.shape != (split["count"],)
            or train.dtype.kind not in "iu" or len(train) < 2 or train.min() < 0 or train.max() >= n
            or np.unique(train).size != len(train)):
        raise ValueError("Invalid official training indices")
    (stage / "full").mkdir()
    (stage / "paper").mkdir()
    for name in ("train", "valid", "test"):
        for filename in (name + ".npy", "y_" + name + ".npy"):
            link(cache / filename, stage / filename, args.out / filename)
    for view in ("full", "paper"):
        files = ["adj.npz", "adj_norm.npz"] + (["type.npy"] if view == "full" else [])
        for name in files:
            link(cache / view / name, stage / view / name, args.out / view / name)

    base = args.standard_cache
    if base is not None and (args.mode != "raw" or args.normalization != "train" or args.projection != "concat"):
        raise ValueError("--standard-cache applies to the unprojected train-standardized raw control")
    src_standard = None
    if args.mode == "raw" and args.normalization == "train" and args.projection == "concat":
        candidate = cache.parent / "cache_standard"
        if base is None and (candidate / "metadata.json").is_file():
            base = candidate
        if base is not None:
            standard = read(base / "metadata.json")["standardization"]
            if (standard["source_sha256"]["metadata.json"] != inputs["metadata.json"]
                    or standard["source_sha256"]["train.npy"] != inputs["train.npy"]
                    or sha256(base / "full/x.npy") != standard["output_sha256"]["full/x.npy"]):
                raise ValueError("Existing raw standardization has a different source or transformed features")
            src_standard = standard["output_sha256"]["full/x.npy"]
    stats, fit_rows = {}, {"paper": len(train)}
    if src_standard is not None:
        link(base / "full/x.npy", stage / "full/x.npy", args.out / "full/x.npy")
        full = np.load(base / "full/x.npy", mmap_mode="r", allow_pickle=False)
    else:
        full = np.lib.format.open_memmap(stage / "full/x.npy", mode="w+", dtype=np.float32,
                                         shape=(sum(counts.values()), args.width))
        by_type = {name: full[sl] for name, sl in region.items()}
        arrays = {}
        for name in names:
            path = "paper/" + name + ".npy"
            inputs[path] = sha256(cache / path)
            x = np.load(cache / path, mmap_mode="r", allow_pickle=False)
            if x.shape != (n, d) or x.dtype != np.float32:
                raise ValueError(f"Incompatible attribute source {path}")
            arrays[name] = x
        print("Fitting paper attributes", list(names), args.projection, args.width, flush=True)
        paper_transform(args, arrays, train, by_type["paper"], stats)
        raw_control = args.mode == "raw" and args.projection == "concat"
        if raw_control:
            inputs["full/x.npy"] = sha256(cache / "full/x.npy")
            old = np.load(cache / "full/x.npy", mmap_mode="r", allow_pickle=False)
            if old.shape != full.shape or old.dtype != np.float32:
                raise ValueError("Invalid raw full-entity matrix")
        graph = None
        if not raw_control or args.normalization == "type-train":
            graph = sparse.load_npz(cache / "full/adj.npz").tocsr()
            if graph.shape != (len(full), len(full)) or graph.nnz != meta["views"]["full"]["nnz"]:
                raise ValueError("Inconsistent full graph dimensions")
        active = {"paper": train}
        # Accumulate every type in the same coordinate system before scaling entity types.
        for dest, src in ENTITY_STEPS:
            if graph is not None:
                rel = graph[region[dest], region[src]].tocsr()
            if raw_control:
                original = old[region[dest]]
                for sl in blocks(len(original), args.row_block):
                    by_type[dest][sl] = ((original[sl] - stats["x_mean"]) / stats["x_std"]
                                         if args.normalization == "train" else original[sl])
            else:
                print("Initializing", dest, "from", src, flush=True)
                aggregate(rel, by_type[src], by_type[dest], args.row_block)
            if args.normalization == "type-train":
                incidence = np.zeros(counts[src], dtype=np.float32)
                incidence[active[src]] = 1
                active[dest] = np.flatnonzero(rel @ incidence)
        if args.normalization == "type-train":
            for name in region:
                # Paper input columns are already train-standardized; PCA coordinates
                # retain their variance under both the pooled and typed treatments.
                if name != "paper":
                    type_normalize(by_type[name], active[name], name, stats, args.row_block)
                    fit_rows[name] = len(active[name])
        full.flush()
        np.savez(stage / "input_stats.npz", **stats)
    if full.shape != (sum(counts.values()), args.width) or full.dtype != np.float32:
        raise ValueError("Unexpected transformed matrix dimensions")
    paper = np.lib.format.open_memmap(stage / "paper/x.npy", mode="w+", dtype=np.float32, shape=(n, args.width))
    for sl in blocks(n, args.row_block):
        paper[sl] = full[sl]
    paper.flush()
    outputs = {"full/x.npy": src_standard or sha256(stage / "full/x.npy"),
               "paper/x.npy": sha256(stage / "paper/x.npy")}
    if stats:
        outputs["input_stats.npz"] = sha256(stage / "input_stats.npz")
    meta.update(feature_width=args.width, paper_features={"x": f"{args.mode} {args.projection} paper attributes"},
                full_features={"paper": "same as paper/x.npy", "author": "written-paper mean",
                               "institution": "affiliated-author mean", "field_of_study": "incident-paper mean"})
    meta["paper_input"] = dict(mode=args.mode, projection=args.projection, normalization=args.normalization,
                               channels=names, input_width=args.width, raw_attribute_width=d, fit_rows=fit_rows,
                               source_statistics="sample column standard deviations, minimum 1e-6; PCA on train "
                                                 "standardized columns, no whitening",
                               typed_fit="training papers and entities reachable from them along the initialization "
                                         "path; typed feature values use official transductive attributes",
                               labels_opened=[], trainable_preprocessing_parameters=0,
                               reused_standardized_full=src_standard is not None, input_sha256=inputs,
                               output_sha256=outputs, adj_sha256=inputs["full/adj.npz"],
                               feature_sha256=outputs["full/x.npy"], elapsed_seconds=monotonic() - clock)
    (stage / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Finished", args.mode, args.projection, args.width, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--standard-cache", type=Path, help="Reuse an existing standardized raw control")
    p.add_argument("--mode", choices=CHANNELS, default="cite-author")
    p.add_argument("--projection", choices=("concat", "pca", "raw-plus-pca"), default="concat")
    p.add_argument("--width", type=int, help="Output attribute width, including retained raw columns")
    p.add_argument("--normalization", choices=("train", "type-train"), default="train")
    p.add_argument("--row-block", type=int, default=8192)
    args = p.parse_args()
    args.cache, args.out = args.cache.absolute(), args.out.absolute()
    sources = [args.cache.resolve(strict=True)]
    if args.standard_cache:
        sources.append(args.standard_cache.resolve(strict=True))
    if (args.row_block < 1 or args.out.exists() or args.out.is_symlink()
            or any(s in args.out.resolve().parents for s in sources)):
        p.error("Use a new output directory outside the input caches and a positive row block")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=args.out.name + "-") as temp:
        stage = Path(temp) / "cache"
        stage.mkdir()
        build(args, stage)
        stage.rename(args.out)
    print("Published", args.out, flush=True)


if __name__ == "__main__":
    main()
