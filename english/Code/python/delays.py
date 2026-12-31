import numpy as np


def delays(x, N, r):
    """Each row holds N values of the series x,
    separated by r steps."""
    q = len(x) - (N - 1) * r
    i = np.arange(q)[:, None] + r * np.arange(N)
    return x[i]
