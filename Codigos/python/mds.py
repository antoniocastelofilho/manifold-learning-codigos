import numpy as np


def mds(D, d):
    """Pontos de R^d com distâncias próximas das de D."""
    B = -0.5 * D**2
    B = B - B.mean(axis=0)
    B = B - B.mean(axis=1, keepdims=True)
    lam, W = np.linalg.eigh(B)             # ordem crescente
    lam, W = lam[::-1][:d], W[:, ::-1][:, :d]
    return W * np.sqrt(np.maximum(lam, 0))
