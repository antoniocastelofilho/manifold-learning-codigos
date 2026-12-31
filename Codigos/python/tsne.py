import numpy as np


def tsne(P, Z, passos=750, exagero=12, taxa=None):
    """Descida do gradiente do t-SNE. P: probabilidades
    dos dados. Z: mapa inicial, com valores pequenos."""
    taxa = taxa or max(len(Z) / exagero / 4, 50)
    V = np.zeros_like(Z)
    for t in range(passos):
        e = exagero if t < 250 else 1
        n = np.sum(Z**2, axis=1)
        N = 1 / (1 + n[:, None] + n - 2 * Z @ Z.T)
        np.fill_diagonal(N, 0)
        F = (e * P - N / N.sum()) * N
        G = 4 * (F.sum(axis=1)[:, None] * Z - F @ Z)
        V = (0.5 if t < 250 else 0.8) * V - taxa * G
        Z = Z + V
    return Z
