import numpy as np


def distancias(X):
    """Distâncias euclidianas entre as linhas de X."""
    q = np.sum(X**2, axis=1)
    D2 = q[:, None] + q[None, :] - 2 * X @ X.T
    np.fill_diagonal(D2, 0)
    return np.sqrt(np.maximum(D2, 0))
