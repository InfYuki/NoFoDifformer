"""Estimate a shrunk two-window class-prior shift from training labels only."""
import json
from pathlib import Path

import numpy as np

if __package__:
    from .year_weights import checked_ids, file_digest, fingerprint
else:
    from year_weights import checked_ids, file_digest, fingerprint


CLASSES = 172


def _train_years(year_cache, ids_path, ids):
    """Verify both cache formats in year_weights.py without reordering any rows."""
    if year_cache.suffix == ".npy":
        meta = json.loads(year_cache.with_name("metadata.json").read_text(encoding="utf8"))
        if (meta.get("source") != "papers100M-bin/raw/data.npz!node_year.npy"
                or meta.get("alignment") != "same row order as papers100m_cheb2/train.npy"
                or meta.get("train_ids_sha256") != file_digest(ids_path)
                or meta.get("year_sha256") != file_digest(year_cache)):
            raise ValueError("Year cache provenance, checksum or training ID order mismatch")
        years = np.load(year_cache, allow_pickle=False)
        if (meta.get("n") != len(ids) or meta.get("dtype") != str(years.dtype)
                or years.shape != ids.shape or years.dtype.kind not in "iu"
                or meta.get("min") != int(years.min()) or meta.get("max") != int(years.max())):
            raise ValueError("Year cache statistics or shape mismatch")
    else:
        with np.load(year_cache, allow_pickle=False) as cache:
            if cache["train_sha256"].item() != fingerprint(ids):
                raise ValueError("Year cache does not match training IDs in their original order")
            years = cache["train_year"]
    if (years.shape != ids.shape or years.dtype.kind not in "iu"
            or np.any(years < 0) or np.any(years > 2017)):
        raise ValueError("Expected one training year per ID, at most 2017, with 0 for unknown")
    return years


def trend_bias(data: Path, year_cache: Path) -> np.ndarray:
    """Return 172 additive logit offsets for the 2016–17 vs 2014–15 change."""
    ids_path = Path(data) / "train.npy"
    ids = checked_ids(np.load(ids_path, allow_pickle=False))
    labels = np.load(Path(data) / "y_train.npy", allow_pickle=False)
    if (labels.shape not in ((len(ids),), (len(ids), 1)) or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= CLASSES):
        raise ValueError("Expected one integer class in [0, 171] per training ID")
    labels = labels.reshape(-1).astype(np.int64, copy=False)
    years = _train_years(Path(year_cache), ids_path, ids)

    def counts(start):
        selected = labels[(years >= start) & (years <= start + 1)]
        if not len(selected):
            raise ValueError(f"No training papers in {start}–{start + 1}")
        return np.bincount(selected, minlength=CLASSES)

    previous, recent = counts(2014), counts(2016)
    p_previous = (previous + 1.) / (previous.sum() + CLASSES)
    p_recent = (recent + 1.) / (recent.sum() + CLASSES)
    # Use unsmoothed support. A class missing in either window contributes zero.
    n = np.minimum(previous, recent)
    bias = np.log(p_recent / p_previous) * (n / (n + 30.))
    return np.clip(bias, -1., 1.).astype(np.float32)
