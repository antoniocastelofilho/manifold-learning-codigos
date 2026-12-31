import numpy as np


def tsne(P, Z, steps=750, exaggeration=12, rate=None):
    """Gradient descent for t-SNE. P: probabilities of
    the data. Z: initial map, with small values."""
    rate = rate or max(len(Z) / exaggeration / 4, 50)
    V = np.zeros_like(Z)
    for t in range(steps):
        e = exaggeration if t < 250 else 1
        n = np.sum(Z**2, axis=1)
        N = 1 / (1 + n[:, None] + n - 2 * Z @ Z.T)
        np.fill_diagonal(N, 0)
        F = (e * P - N / N.sum()) * N
        G = 4 * (F.sum(axis=1)[:, None] * Z - F @ Z)
        V = (0.5 if t < 250 else 0.8) * V - rate * G
        Z = Z + V
    return Z
