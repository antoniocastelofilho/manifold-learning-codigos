import numpy as np


def graph(D, K):
    """Graph of the K neighbors: the matrix of the distances between
    connected points, with infinity for the pairs not connected."""
    q = len(D)
    G = np.full((q, q), np.inf)
    nbr = np.argsort(D, axis=1)[:, 1:K + 1]
    i = np.arange(q)[:, None]
    G[i, nbr] = D[i, nbr]
    return np.minimum(G, G.T)
