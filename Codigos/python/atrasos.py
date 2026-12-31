import numpy as np


def atrasos(x, N, r):
    """Cada linha guarda N valores da série x,
    separados por r passos."""
    q = len(x) - (N - 1) * r
    i = np.arange(q)[:, None] + r * np.arange(N)
    return x[i]
