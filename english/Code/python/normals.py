import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    minimum_spanning_tree, breadth_first_order)


def normals(X, nbr):
    """Normals by local PCA, oriented along a tree.
    nbr[i]: indices of i and of its neighbors."""
    q, K = nbr.shape
    Y = X[nbr] - X[nbr].mean(axis=1, keepdims=True)
    C = Y.transpose(0, 2, 1) @ Y
    N = np.linalg.eigh(C)[1][:, :, 0]
    i, j = np.repeat(np.arange(q), K), nbr.ravel()
    c = 1.001 - np.abs(np.sum(N[i] * N[j], axis=1))
    c[i == j] = 0
    G = coo_matrix((c, (i, j)), shape=(q, q)).tocsr()
    G = minimum_spanning_tree(G.maximum(G.T))
    order, parent = breadth_first_order(G, 0, directed=False)
    for a in order[1:]:
        if N[a] @ N[parent[a]] < 0:
            N[a] = -N[a]
    return N
