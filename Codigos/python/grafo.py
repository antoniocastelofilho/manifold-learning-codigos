import numpy as np


def grafo(D, K):
    """Grafo dos K vizinhos: a matriz das distâncias entre
    dados ligados, com infinito nos pares sem ligação."""
    q = len(D)
    G = np.full((q, q), np.inf)
    viz = np.argsort(D, axis=1)[:, 1:K + 1]
    i = np.arange(q)[:, None]
    G[i, viz] = D[i, viz]
    return np.minimum(G, G.T)
