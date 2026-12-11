"""Prepare ogbn-mag v2 paper metapaths and the optional all-entity graph."""

import argparse
from contextlib import ExitStack, contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse


TYPES = ("paper", "author", "institution", "field_of_study")
NODE_COUNTS = dict(zip(TYPES, (736389, 1134649, 8740, 59965)))
RELATIONS = {
    ("paper", "cites", "paper"): 5416271,
    ("author", "writes", "paper"): 7145660,
    ("author", "affiliated_with", "institution"): 1043998,
    ("paper", "has_topic", "field_of_study"): 7505078,
}
SPLITS = {"train": (629571, 2010, 2017), "valid": (64879, 2018, 2018),
          "test": (41939, 2019, 2019)}
WIDTH = 128


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Source:
    def __init__(self, path, stack):
        marker = "raw/num-node-dict.csv.gz"
        self.zip = None
        if path.is_file():
            self.zip = stack.enter_context(zipfile.ZipFile(path))
            roots = [n[:-len(marker)] for n in self.zip.namelist()
                     if n == marker or n.endswith("/" + marker)]
        else:
            candidates = [path, path / "mag", path / "ogbn_mag"]
            if path.name == "raw":
                candidates.append(path.parent)
            roots = [p for p in candidates if (p / marker).is_file()]
        if len(roots) != 1:
            raise ValueError(f"Expected one OGB dataset root below {path}, found {roots}")
        self.root = roots[0]

    @contextmanager
    def open(self, name):
        opener = self.zip.open(self.root + name) if self.zip else (self.root / name).open("rb")
        with opener as stream, gzip.GzipFile(fileobj=stream) as unpacked:
            yield unpacked

    def read(self, name, **kwargs):
        with self.open(name) as stream:
            return pd.read_csv(stream, **kwargs)


def matrix_file(directory, name, rows):
    return np.lib.format.open_memmap(directory / (name + ".npy"), mode="w+",
                                    dtype=np.float32, shape=(rows, WIDTH))


def read_features(source, dest, row_block):
    path = "raw/node-feat/paper/node-feat.csv.gz"
    start = 0
    with source.open(path) as stream:
        for frame in pd.read_csv(stream, header=None, dtype=np.float32, chunksize=row_block):
            values = frame.to_numpy()
            if values.shape[1] != WIDTH or not np.isfinite(values).all():
                raise ValueError(f"Invalid paper features at row {start}")
            end = start + len(values)
            dest[start:end] = values
            start = end
    if start != len(dest):
        raise ValueError(f"Read {start} feature rows, expected {len(dest)}")
    dest.flush()


def write_targets(source, out, n):
    labels = source.read("raw/node-label/paper/node-label.csv.gz", header=None,
                         dtype=np.int64).to_numpy().reshape(-1)
    years = source.read("raw/node-feat/paper/node_year.csv.gz", header=None,
                        dtype=np.int32).to_numpy().reshape(-1)
    if len(labels) != n or len(years) != n or not np.array_equal(np.unique(labels), np.arange(349)):
        raise ValueError("Unexpected paper labels, years, or venue vocabulary")
    info = {}
    seen = np.zeros(n, dtype=bool)
    for split, expected in SPLITS.items():
        ids = source.read(f"split/time/paper/{split}.csv.gz", header=None,
                          dtype=np.int64).to_numpy().reshape(-1)
        if ids.size != expected[0] or ids.min() < 0 or ids.max() >= n:
            raise ValueError(f"Invalid paper indices in {split}")
        if seen[ids].any() or np.unique(ids).size != ids.size:
            raise ValueError(f"Duplicate paper indices in {split}")
        seen[ids] = True
        year_min, year_max = int(years[ids].min()), int(years[ids].max())
        if (year_min, year_max) != expected[1:]:
            raise ValueError(f"Unexpected publication years in {split}")
        ids_path, labels_path = out / (split + ".npy"), out / ("y_" + split + ".npy")
        np.save(ids_path, ids)
        np.save(labels_path, labels[ids])
        info[split] = dict(count=len(ids), year_min=year_min, year_max=year_max,
                           ids_sha256=sha256(ids_path), labels_sha256=sha256(labels_path))
    if not seen.all():
        raise ValueError("Time split fails to cover all paper nodes")
    return info


def relation_matrix(source, triplet, n_edges, shape):
    directory = "raw/relations/" + "___".join(triplet)
    declared = source.read(directory + "/num-edge-list.csv.gz", header=None).iat[0, 0]
    if declared != n_edges:
        raise ValueError(f"{triplet} has unexpected edge count {declared}")
    coordinates = np.empty((2, n_edges), dtype=np.int32)
    start = 0
    with source.open(directory + "/edge.csv.gz") as stream:
        for frame in pd.read_csv(stream, header=None, dtype=np.int32, chunksize=250000):
            end = start + len(frame)
            if frame.shape[1] != 2:
                raise ValueError(f"Invalid edge table in {directory}")
            coordinates[:, start:end] = frame.to_numpy().T
            start = end
    if start != n_edges:
        raise ValueError(f"Incomplete edge table in {directory}")
    matrix = sparse.csr_matrix((np.ones(n_edges, np.float32), tuple(coordinates)), shape=shape)
    matrix.data.fill(1)
    return matrix


def aggregate(matrix, features, dest, row_block):
    """Mean source-neighbor features at each destination, zero at degree zero."""
    if matrix.shape != (len(dest), len(features)):
        raise ValueError("Incompatible relation and features")
    for start in range(0, len(dest), row_block):
        end = min(start + row_block, len(dest))
        rows = matrix[start:end]
        values = rows @ features
        values /= np.maximum(np.diff(rows.indptr), 1).astype(np.float32)[:, None]
        dest[start:end] = values


def write_graph(directory, adj, row_block):
    """Store both a binary CSR and D^-1/2 A D^-1/2 without added self-loops."""
    adj = adj.tocsr()
    adj.sort_indices()
    sparse.save_npz(directory / "adj.npz", adj, compressed=False)
    norm = adj.copy()
    degree = np.diff(adj.indptr)
    inv_sqrt = 1 / np.sqrt(np.maximum(degree, 1).astype(np.float32))
    for start in range(0, adj.shape[0], row_block):
        end = min(start + row_block, adj.shape[0])
        left, right = adj.indptr[start], adj.indptr[end]
        norm.data[left:right] = (np.repeat(inv_sqrt[start:end], degree[start:end])
                                 * inv_sqrt[adj.indices[left:right]])
    sparse.save_npz(directory / "adj_norm.npz", norm, compressed=False)
    return dict(nodes=adj.shape[0], nnz=int(adj.nnz), isolated=int((degree == 0).sum()))


def build_views(source, out, scratch, counts, row_block, full):
    paper = out / "paper"
    paper.mkdir()
    paper_count = counts["paper"]
    x = matrix_file(paper, "x", paper_count)
    print("Reading paper features", flush=True)
    read_features(source, x, row_block)
    relations = {}
    rel_info = {}
    for triplet, edges in RELATIONS.items():
        print("Reading", triplet[1], flush=True)
        matrix = relation_matrix(source, triplet, edges, (counts[triplet[0]], counts[triplet[2]]))
        relations[triplet[1]] = matrix
        rel_info["___".join(triplet)] = dict(raw_edges=edges, unique_edges=int(matrix.nnz))
    cite, writes, affiliation, topic = (relations[k] for k in ("cites", "writes", "affiliated_with", "has_topic"))
    adj = cite.maximum(cite.T).tocsr()
    if np.any(adj.diagonal()):
        adj.setdiag(0)
        adj.eliminate_zeros()
    view_info = {"paper": write_graph(paper, adj, row_block)}
    offsets = {}
    n_entities = 0
    for name in TYPES:
        offsets[name] = n_entities
        n_entities += counts[name]
    if full:
        graph_dir = out / "full"
        graph_dir.mkdir()
        full_x = matrix_file(graph_dir, "x", n_entities)
        types = np.lib.format.open_memmap(graph_dir / "type.npy", mode="w+", dtype=np.int8,
                                          shape=(n_entities,))
        representations = {}
        for idx, name in enumerate(TYPES):
            part = slice(offsets[name], offsets[name] + counts[name])
            types[part] = idx
            representations[name] = full_x[part]
        representations["paper"][:] = x
    else:
        representations = {name: matrix_file(scratch, name, counts[name]) for name in TYPES[1:]}
    print("Aggregating relationship features", flush=True)

    def paper_mean(name, matrix, features):
        dest = matrix_file(paper, name, paper_count)
        aggregate(matrix, features, dest, row_block)
        dest.flush()

    paper_mean("cite_out", cite, x)
    paper_mean("cite_in", cite.T.tocsr(), x)
    author = representations["author"]
    institution = representations["institution"]
    field = representations["field_of_study"]
    aggregate(writes, x, author, row_block)
    paper_authors = writes.T.tocsr()
    paper_mean("pap", paper_authors, author)
    aggregate(affiliation.T.tocsr(), author, institution, row_block)
    author_affil = matrix_file(scratch, "author_affil", counts["author"])
    aggregate(affiliation, institution, author_affil, row_block)
    paper_mean("paiap", paper_authors, author_affil)
    del paper_authors, author_affil
    aggregate(topic.T.tocsr(), x, field, row_block)
    paper_mean("pfp", topic, field)
    if full:
        print("Writing full four-relation CSR", flush=True)
        full_x.flush()
        full_adj = sparse.bmat([[adj, writes.T, None, topic],
                                [writes, None, affiliation, None],
                                [None, affiliation.T, None, None],
                                [topic.T, None, None, None]], format="csr", dtype=np.float32)
        view_info["full"] = write_graph(graph_dir, full_adj, row_block)
    return offsets, rel_info, view_info


def prepare(args):
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Cache destination must be new or empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        source = Source(args.source.resolve(), stack)
        counts = {str(k): int(v) for k, v in source.read("raw/num-node-dict.csv.gz").iloc[0].items()}
        if counts != NODE_COUNTS:
            raise ValueError(f"Unexpected ogbn-mag v2 node counts {counts}")
        triplets = source.read("raw/triplet-type-list.csv.gz", header=None).itertuples(index=False, name=None)
        if set(triplets) != set(RELATIONS):
            raise ValueError("Unexpected relation vocabulary")
        # Publish a completely built cache with a single rename on the same volume.
        stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=out.name + "-", dir=out.parent)))
        build = stage / "cache"
        build.mkdir()
        splits = write_targets(source, build, counts["paper"])
        offsets, rel_info, views = build_views(source, build, stage, counts, args.row_block, args.full)
        info = dict(dataset="ogbn-mag", release=2, split="time", num_classes=349, feature_width=WIDTH,
                    num_nodes_by_type=counts, type_order=TYPES, offsets=offsets, splits=splits,
                    relations=rel_info, views=views, source=str(args.source.resolve()),
                    source_zip_sha256=sha256(args.source) if args.source.is_file() else None,
                    feature_protocol="Transductive, official graph and paper features across all years. "
                                     "Only paper targets are supervised. Each metapath step averages unique neighbors; "
                                     "empty neighborhoods yield zeros. No label or year is a feature.",
                    paper_features={"x": "paper word2vec", "pap": "paper-author-paper",
                                    "paiap": "paper-author-institution-author-paper",
                                    "pfp": "paper-field_of_study-paper",
                                    "cite_in": "mean citing-paper features",
                                    "cite_out": "mean cited-paper features"},
                    full_features={"paper": "paper word2vec", "author": "mean written-paper features",
                                   "institution": "mean affiliated-author features",
                                   "field_of_study": "mean incident-paper features"},
                    adjacency="Binary union of relations and reverses, diagonal removed. "
                              "adj_norm.npz uses symmetric D^-1/2 A D^-1/2.")
        (build / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            out.rmdir()
        build.rename(out)
    print("Prepared", out, json.dumps(views), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Official mag.zip or extracted dataset root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Also build the homogeneous all-entity graph")
    parser.add_argument("--row-block", type=int, default=8192)
    args = parser.parse_args()
    if args.row_block < 1:
        parser.error("--row-block must be positive")
    prepare(args)
