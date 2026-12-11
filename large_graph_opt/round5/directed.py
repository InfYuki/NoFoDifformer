"""Signed citation-direction residual for the shared arxiv graph block."""

import hashlib

import numpy as np
from scipy import sparse
import torch
from torch import nn


DIRECTIONS = ("default", "identity", "real", "shuffled")
SHUFFLE_SEED = 20261210


def edge_hash(src, dst):
    pairs = np.column_stack((src, dst)).astype("<i8", copy=False)
    return hashlib.sha256(np.ascontiguousarray(pairs).data).hexdigest()


def build_operator(edges, nodes, direction):
    """Canonicalize citation edges and form the skew matrix once on CPU."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}")
    edges = np.asarray(edges)
    if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu" or nodes < 1
            or edges.size and (edges.min() < 0 or edges.max() >= nodes)):
        raise ValueError("Expected integer edge pairs within the official node range")
    src, dst = edges.astype(np.int64, copy=False).T
    distinct = src != dst
    keys = np.unique(src[distinct] * nodes + dst[distinct])
    src, dst = np.divmod(keys, nodes)
    active = direction in ("real", "shuffled")
    metadata = dict(nodes=nodes, input_edges_sha256=edge_hash(src, dst), unique_directed_edges=len(keys),
                    self_loops_removed=int((~distinct).sum()), duplicates_removed=int(distinct.sum()-len(keys)),
                    effective_edges_sha256=None, skew_operator_sha256=None, shuffle_seed=None,
                    flipped_pairs=0, total_propagation_steps_per_forward=9 if active else 6)
    if not active:
        return None, metadata

    reverse_present = np.isin(dst * nodes + src, keys, assume_unique=True)
    metadata["reciprocal_pairs"] = int(reverse_present.sum() // 2)
    if direction == "shuffled":
        singles = np.flatnonzero(~reverse_present)
        unordered = np.minimum(src[singles], dst[singles]) * nodes + np.maximum(src[singles], dst[singles])
        singles = singles[np.argsort(unordered)]
        rng = np.random.default_rng(SHUFFLE_SEED)
        flipped = singles[rng.integers(0, 2, len(singles)).astype(bool)]
        src[flipped], dst[flipped] = dst[flipped], src[flipped]
        order = np.argsort(src * nodes + dst)
        src, dst = src[order], dst[order]
        metadata.update(shuffle_seed=SHUFFLE_SEED, flipped_pairs=len(flipped))
    metadata["effective_edges_sha256"] = edge_hash(src, dst)
    dout = np.bincount(src, minlength=nodes)
    din = np.bincount(dst, minlength=nodes)
    normalized = 1. / np.sqrt(dout[src].astype(np.float64) * din[dst])
    f = sparse.csr_matrix((normalized, (src, dst)), shape=(nodes, nodes))
    skew = (f - f.T).tocsr()
    skew.eliminate_zeros()
    skew.sort_indices()
    coo = skew.tocoo()
    row, col = coo.row.astype("<i8"), coo.col.astype("<i8")
    value = coo.data.astype("<f4")
    fingerprint = hashlib.sha256()
    for vector in (row, col, value):
        fingerprint.update(vector.data)
    metadata.update(skew_operator_sha256=fingerprint.hexdigest(), skew_nnz=len(row))
    return (row, col, value), metadata


def aggregate(model, h):
    messages = h.index_select(0, model.direction_col) * model.direction_value
    return torch.zeros_like(h).index_add(0, model.direction_row, messages)


def install(net, direction, operator):
    if direction == "default":
        return
    net.direction_gain = nn.Parameter(net.band_coeff.new_zeros(net.band_coeff.shape[-1]))
    if direction != "identity":
        row, col, value = operator
        net.register_buffer("direction_row", torch.as_tensor(row, device=net.band_coeff.device), persistent=False)
        net.register_buffer("direction_col", torch.as_tensor(col, device=net.band_coeff.device), persistent=False)
        net.register_buffer("direction_value", net.band_coeff.new_tensor(value).unsqueeze(1), persistent=False)
    transform = net.transformer_encoder

    def with_direction(h, spectral, layer):
        directed = h if direction == "identity" else aggregate(net, h)
        return transform(h, spectral + net.direction_gain * directed, layer)

    net.transformer_encoder = with_direction
