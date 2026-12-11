"""Label-free structural features for an undirected, unweighted graph."""
import numpy as np
from scipy import sparse


def undirected_adjacency(edges, nodes):
    edges = np.asarray(edges)
    src, dst = edges.T
    keep = src != dst
    a = sparse.csr_matrix(
        (np.ones(np.count_nonzero(keep), dtype=np.float32), (src[keep], dst[keep])),
        shape=(nodes, nodes),
    )
    a = a.maximum(a.T).tocsr()
    a.data.fill(1)
    return a


def degree_features(adjacency):
    """Return a node's degree profile and the mean profile of its neighbors."""
    degree = np.diff(adjacency.indptr).astype(np.float32)
    log_degree = np.log2(1 + degree)
    # Fixed centers remove any dependence on split labels or held-out statistics.
    centers = np.array([0., 1., 1.5, 2., 2.5, 3., 4., 5., 7., 9.], dtype=np.float32)
    basis = np.exp(-2 * np.square(log_degree[:, None] - centers))
    profile = np.column_stack((log_degree, basis))
    neighbors = (adjacency @ profile) / np.maximum(degree[:, None], 1)
    return np.concatenate((profile, neighbors), axis=1)
