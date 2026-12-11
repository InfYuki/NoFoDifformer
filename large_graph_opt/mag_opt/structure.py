"""Append unsupervised typed-incidence embeddings to a MAG feature cache."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import linalg, sparse

from large_graph_opt.mag_opt.features import normalize, sha


def left_embedding(a, width, seed, iterations):
    a = a.tocsr().astype(np.float32)
    a.data.fill(1)
    a.eliminate_zeros()
    row_degree = np.diff(a.indptr)
    col_degree = np.bincount(a.indices, minlength=a.shape[1])
    # Regularization prevents a single isolated author-paper pair from
    # becoming a unit singular mode indistinguishable from a community.
    row_weight = (row_degree.astype(np.float32) + 5)**-.5
    col_weight = (col_degree.astype(np.float32) + 5)**-.5
    a.data[:] = np.repeat(row_weight, row_degree) * col_weight[a.indices]
    rng = np.random.default_rng(seed)
    target = rng.standard_normal((a.shape[1], width+24), dtype=np.float32)
    q = a @ target
    del target
    at = a.T.tocsr()
    for _ in range(iterations):
        q = linalg.qr(q, mode="economic", check_finite=False, overwrite_a=True)[0]
        q = a @ (at @ q)
    q = linalg.qr(q, mode="economic", check_finite=False, overwrite_a=True)[0]
    b = at @ q
    eig, axes = linalg.eigh(b.T @ b, check_finite=False)
    eig = np.maximum(eig[-width:][::-1], 0)
    result = (q @ axes[:, -width:][:, ::-1]) * eig**.25
    return result, np.sqrt(eig)


def build(args, out):
    base = args.base
    meta = json.loads((base/"metadata.json").read_text())
    original = json.loads((args.cache/"metadata.json").read_text())
    if meta["input_sha256"]["metadata.json"] != sha(args.cache/"metadata.json"):
        raise ValueError("Dataset identity differs")
    for name, digest in meta["sha256"].items():
        if Path(name).name != name or sha(base/name) != digest:
            raise ValueError(name)
        os.link(base/name,out/name)
    train = np.load(args.cache/"train.npy")
    graph = sparse.load_npz(args.cache/"full/adj.npz").tocsr()
    rows = {}
    for name, start in original["offsets"].items():
        rows[name] = slice(start,start+original["num_nodes_by_type"][name])
    papers = rows["paper"]
    writes = graph[papers,rows["author"]].tocsr()
    matrices = {"sv_cite": graph[papers,papers], "sv_author": writes,
                "sv_field":graph[papers,rows["field_of_study"]],
                "sv_inst":writes @ graph[rows["author"],rows["institution"]]}
    del graph
    stats = {}
    for i,(name,a) in enumerate(matrices.items()):
        print(name, a.shape, a.nnz, flush=True)
        x, singular = left_embedding(a, meta["feature_width"], args.seed+i, args.iterations)
        normalize(name, x, train, out, stats, 8192)
        stats[name+"_singular"] = singular
        del x
    np.savez(out/"structure_stats.npz", **stats)
    meta["structure"] = dict(seed=args.seed, subspace_iterations=args.iterations,
                             regularization=5, base_sha256=sha(base/"metadata.json"),
                             adjacency_sha256=sha(args.cache/"full/adj.npz"))
    for name in matrices:
        meta["tokens"].append(name)
        meta["sha256"][name+".npy"] = sha(out/(name+".npy"))
    meta["sha256"]["structure_stats.npz"] = sha(out/"structure_stats.npz")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("cache","base","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--seed",type=int,default=941)
    p.add_argument("--iterations",type=int,default=3)
    args=p.parse_args()
    if args.out.exists() or args.iterations < 1:
        p.error("A fresh output directory and positive iteration count are required")
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        stage=Path(scratch)/"features"
        stage.mkdir()
        build(args,stage)
        stage.rename(args.out)
