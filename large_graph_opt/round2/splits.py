"""Development partitions drawn exclusively from official training nodes."""
import hashlib
from pathlib import Path

import numpy as np


def development_indices(dataset, root, official_train, labels, unit):
    train = np.asarray(official_train, dtype=np.int64).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if dataset == "roman-empire":
        if unit not in (0, 1, 2):
            raise ValueError("Roman-empire development unit must be 0, 1, or 2")
        rng = np.random.default_rng(42 + unit)
        groups = [[], [], []]
        for category in np.unique(y[train]):
            ids = rng.permutation(train[y[train] == category])
            if len(ids) < 3:
                raise ValueError(f"Class {category} has fewer than three training examples")
            held = max(1, round(len(ids) * .15))
            for part, values in zip(groups, np.split(ids, [len(ids) - 2 * held, len(ids) - held])):
                part.append(values)
        parts = tuple(np.sort(np.concatenate(group)) for group in groups)
    elif dataset == "ogbn-arxiv":
        if unit not in (0, 1):
            raise ValueError("ogbn-arxiv development unit must be 0 or 1")
        root = Path(root)
        path = root / "arxiv" / "raw" / "node_year.csv.gz"
        if not path.is_file():
            path = root / "node_year.csv.gz"
        years = np.loadtxt(path, dtype=np.int64, delimiter=",").reshape(-1)
        if years.size != y.size:
            raise ValueError("Year file and labels have different node counts")
        cutoff = 2014 + unit
        dates = years[train]
        parts = train[dates <= cutoff], train[dates == cutoff + 1], train[dates == cutoff + 2]
    else:
        raise ValueError(f"Unsupported dataset {dataset}")
    joined = np.concatenate(parts)
    if any(part.size == 0 for part in parts) or np.unique(joined).size != joined.size:
        raise ValueError("Development splits must be nonempty and mutually disjoint")
    if not np.isin(joined, train).all():
        raise ValueError("Development split contains nodes outside the official training mask")
    if not np.isin(np.unique(y[joined]), np.unique(y[parts[0]])).all():
        raise ValueError("Fitting data do not cover all labels present in the development splits")
    return parts


def split_metadata(parts):
    return {
        label: dict(nodes=len(ids), sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest())
        for label, ids in zip(("train", "early", "dev"), parts)
    }
