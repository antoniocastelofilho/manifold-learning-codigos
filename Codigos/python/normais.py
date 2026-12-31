import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    minimum_spanning_tree, breadth_first_order)


def normais(X, viz):
    """Normais por PCA local, orientadas ao longo de uma
    árvore. viz[i]: índices de i e dos seus vizinhos."""
    q, K = viz.shape
    Y = X[viz] - X[viz].mean(axis=1, keepdims=True)
    C = Y.transpose(0, 2, 1) @ Y
    N = np.linalg.eigh(C)[1][:, :, 0]
    i, j = np.repeat(np.arange(q), K), viz.ravel()
    c = 1.001 - np.abs(np.sum(N[i] * N[j], axis=1))
    c[i == j] = 0
    G = coo_matrix((c, (i, j)), shape=(q, q)).tocsr()
    G = minimum_spanning_tree(G.maximum(G.T))
    ordem, pai = breadth_first_order(G, 0, directed=False)
    for a in ordem[1:]:
        if N[a] @ N[pai[a]] < 0:
            N[a] = -N[a]
    return N
