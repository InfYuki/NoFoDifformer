"""Label-free multiscale graph features. Roman uses an undirected graph throughout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch


def transition(adjacency):
    degree = np.asarray(adjacency.sum(1)).ravel()
    return adjacency.multiply((1 / np.maximum(degree, 1))[:, None]).tocsr(), degree


def calculate(root, output, dataset):
    roman = dataset == "roman-empire"
    graph = torch.load(root / "nofo_cache" / dataset / "graph.pt", map_location="cpu", weights_only=True)
    x = np.ascontiguousarray(graph[2].numpy(), dtype=np.float32)
    nodes = len(x)
    del graph
    with np.load(root / ("roman_empire.npz" if roman else "arxiv_edges.npz")) as z:
        edges = z["edges"]
    adj = sparse.csr_matrix((np.ones(len(edges), np.float32), edges.T), shape=(nodes, nodes))
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data.fill(1.)
    undirected = adj.maximum(adj.T).tocsr()
    transitions = [transition(undirected)] if roman else [transition(adj), transition(adj.T.tocsr())]
    output.mkdir(parents=True, exist_ok=True)
    records = {}

    def save(name, matrices):
        features = np.ascontiguousarray(np.column_stack(matrices), dtype=np.float32)
        if features.shape[0] != nodes or not np.isfinite(features).all():
            raise ValueError(name)
        path = output / f"{dataset}-{name}.npy"
        with path.open("xb") as f:
            np.save(f, features, allow_pickle=False)
        records[name] = dict(columns=features.shape[1], sha256=hashlib.sha256(features.data).hexdigest())

    # Return probability after two undirected steps and its neighbourhood moments.
    matrix, degree = transition(undirected)
    ret = np.asarray(matrix.multiply(matrix.T).sum(1)).ravel()
    start = np.column_stack([ret, np.log1p(degree), *(np.log1p(d) for _,d in transitions)]).astype(np.float32)
    structure = [start]
    context = []
    for p, d in transitions:
        moments = np.column_stack((start, start**2))
        mass = np.ones(nodes, dtype=np.float32)
        hidden = x
        for step in range(1, 9):
            moments = p @ moments
            mass = .15 + .85 * (p.T @ mass)
            hidden = .15*x + .85*(p @ hidden)
            if step in (1,2,4,8):
                structure.extend([moments,np.log1p(mass)])
            if step in (2,8):
                context.append(hidden.copy())
    save("walk_structure",structure)
    save("walk_context",context)
    if not roman:
        year = np.loadtxt(root / "arxiv/raw/node_year.csv.gz", dtype=np.float32, delimiter=",").reshape(-1)
        if len(year) != nodes:
            raise ValueError("Publication years do not align with features")
        year = year - 2000
        age = []
        for p,d in transitions:
            mean = p @ year
            age.extend([np.where(d>0, mean-year, 0),
                        np.sqrt(np.maximum(p @ (year**2) - mean**2, 0)), np.log1p(d)])
        save("citation_age",age)
    (output / f"{dataset}-walk.json").write_text(json.dumps(records,indent=2))
    print(dataset, records, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=("roman-empire","ogbn-arxiv"))
    parser.add_argument("--root",type=Path,default=Path("data"))
    parser.add_argument("--out",type=Path,default=Path("features"))
    args=parser.parse_args()
    calculate(args.root,args.out,args.dataset)
