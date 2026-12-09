"""Replay frozen GrokFormer weights and audit the class composition of the evaluation."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from ablations.protocol import DATASETS, get_split, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index_hash(index):
    return hashlib.sha256(index.numpy().tobytes()).hexdigest()


def check_node_ids(dataset, eigenvalues, basis, features, labels):
    """Compare the actual cache to raw node IDs and to the file's row ordering."""
    raw = ROOT / "node_raw_data" / dataset / "raw"
    node_path, edge_path = raw / "out1_node_feature_label.txt", raw / "out1_graph_edges.txt"
    rows = [line.split("\t") for line in node_path.read_text().splitlines()[1:] if line.strip()]
    ids = np.array([int(r[0]) for r in rows])
    n = len(rows)
    if not np.array_equal(np.sort(ids), np.arange(n)):
        raise ValueError("Node ID set differs from cache in " + dataset)
    raw_y = np.array([int(r[2]) for r in rows])
    raw_x = np.zeros(features.shape, dtype=np.float32)
    for i, (_, feat, _) in enumerate(rows):
        values = np.fromstring(feat, sep=",", dtype=int)
        if dataset == "actor":
            raw_x[i, values] = 1.
        else:
            raw_x[i] = values
    raw_x /= np.maximum(1., raw_x.sum(1, keepdims=True))
    edges = np.loadtxt(str(edge_path), delimiter="\t", skiprows=1, dtype=int)
    adjacency = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n)).tocsr()
    adjacency = (adjacency + adjacency.T).tocsr()
    adjacency.data[:] = 1.
    scale = sparse.diags(np.maximum(1., np.asarray(adjacency.sum(1)).ravel())**-0.5)
    norm_adj = (scale @ adjacency @ scale).tocsr()
    # Nontrivial modes avoid insensitivity of repeated eigenvalues near one.
    informative = np.flatnonzero(np.abs(1. - eigenvalues.numpy()) > 0.15)
    modes = informative[np.linspace(0, len(informative)-1, 24, dtype=int)]
    vec = basis[:, modes].double().numpy()
    expected = (1. - eigenvalues.numpy()[modes]) * vec
    def residual(a):
        return float(np.linalg.norm(a @ vec - expected) / np.linalg.norm(vec))
    def match(order):
        return dict(features=int(np.isclose(raw_x[order], features.numpy(), rtol=1e-6, atol=1e-8).all(1).sum()),
                    labels=int((raw_y[order] == labels.numpy()).sum()))
    return dict(nodes=n, file_rows_not_at_node_id=int((ids != np.arange(n)).sum()),
                matches_by_file_row=match(np.arange(n)), matches_by_node_id=match(np.argsort(ids)),
                basis_residual_id_order=residual(norm_adj), basis_residual_file_order=residual(norm_adj[ids][:, ids]),
                tested_eigenvectors=modes.tolist(), nodes_sha256=sha256(node_path), edges_sha256=sha256(edge_path))


@torch.no_grad()
def replay(dataset, root, prior, archive, spec, device):
    data = ROOT / "data" / (dataset + ".pt")
    frozen_path = prior / dataset / "grok" / "frozen.json"
    frozen = read(frozen_path)
    dev_protocol = frozen_path.with_name("protocol.json")
    if (sha256(data) != spec["data_sha256"] or sha256(frozen_path) != spec["grok_frozen_sha256"]
            or frozen["protocol_sha256"] != sha256(dev_protocol) or frozen["config"] != spec["grok"]):
        raise ValueError("Archived inputs differ on " + dataset)
    dev_seeds = frozen["dev_seeds"]
    e, u, x, y = torch.load(data, map_location="cpu")
    onehot = y.dim() == 2 and y.size(1) > 1
    unknown = y.abs().sum(1) == 0 if onehot else torch.zeros(len(y), dtype=torch.bool)
    y = y.argmax(1) if onehot else y.view(-1)
    nclass = int(y.max()) + 1
    dev_val = torch.zeros(len(y), dtype=torch.bool)
    for seed in dev_seeds:
        dev_val[get_split(y, nclass, seed)[1]] = True
    graph = [v.to(device) for v in (e, u, x)]
    kwargs = {k: v for k, v in spec["grok"].items() if k not in ("epoch", "patience", "lr", "weight_decay")}
    refs = read(root / dataset / "class_counts.json")
    rows = []
    for seed in range(9201, 9211):
        folder = root / dataset / "grok" / str(seed)
        record = read(folder / "result.json")
        tr, va, te = get_split(y, nclass, seed)
        parts = (tr, va, te)
        hashes = [index_hash(i) for i in parts]
        counts = {k: y[idx].bincount(minlength=nclass).tolist()
                  for k, idx in zip(("train", "valid", "test"), parts)}
        if (not torch.equal(torch.cat(parts).sort().values, torch.arange(len(y)))
                or hashes != record["split_hashes"] or counts != refs[str(seed)]
                or record["config"] != frozen["config"] or record["seed"] != seed or record["arm"] != "grok"):
            raise ValueError("Unexpected split or model identity at %s" % folder)
        net = archive.GrokFormer(nclass, x.size(1), **kwargs).to(device)
        net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu"), strict=True)
        net.eval()
        logits = net(*graph)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits at %s" % folder)
        pred = logits.argmax(1).cpu()
        for idx, key in ((va, "val_accuracy"), (te, "test_accuracy")):
            if not math.isclose(int((pred[idx] == y[idx]).sum()) / len(idx), record[key],
                                rel_tol=0., abs_tol=1e-7):
                raise ValueError("Score mismatch at %s" % folder)
        cm = torch.bincount(nclass * y[te] + pred[te], minlength=nclass**2).reshape(nclass, nclass)
        covered = cm.sum(1) > 0
        val_majority = int(y[va].bincount(minlength=nclass).argmax())
        rows.append(dict(seed=seed, counts=counts, confusion=cm.tolist(), split_hashes=hashes,
                         weight_sha256=sha256(folder / "best.pt"), val_accuracy=record["val_accuracy"],
                         test_accuracy=int(cm.diag().sum()) / len(te),
                         observed_class_macro_recall=float((cm.diag()[covered].double() / cm.sum(1)[covered]).mean()),
                         validation_majority_class=val_majority,
                         constant_accuracy=int((y[te] == val_majority).sum()) / len(te),
                         test_in_any_tuning_validation=int(dev_val[te].sum()),
                         unlabeled_by_partition=[int(unknown[i].sum()) for i in parts]))
    alignment = check_node_ids(dataset, e, u, x, y) if dataset in ("actor", "texas") else None
    return dict(config_sha256=sha256(frozen_path), data_sha256=spec["data_sha256"], raw_alignment=alignment,
                class_counts=y.bincount(minlength=nclass).tolist(), zero_onehot_rows=int(unknown.sum()),
                tuning_validation_seeds=dev_seeds, runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/nofo_band_decay"))
    parser.add_argument("--prior", type=Path, default=Path("runs/nofo_joint_optuna"))
    parser.add_argument("--upstream", type=Path, default=Path("runs/grokformer_reproduction/upstream/model.py"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    protocol = read(args.root / "protocol.json")
    expected = protocol["sources"]["upstream/model.py"]
    if sha256(args.upstream) != expected or protocol["seeds"] != list(range(9201, 9211)):
        raise ValueError("Unexpected source or confirmation seeds")
    spec = importlib.util.spec_from_file_location("grok_audit_reference", args.upstream)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    audits = {ds: replay(ds, args.root, args.prior, model, protocol["datasets"][ds], args.device)
              for ds in DATASETS}
    print(json.dumps(dict(model_sha256=expected, torch_version=str(torch.__version__),
                          protocol_sha256=sha256(args.root / "protocol.json"), datasets=audits),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
