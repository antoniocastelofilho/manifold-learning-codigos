import numpy as np


def dimension_distances(D, K):
    """Dimension estimated from the distances to the K
    nearest neighbors. With K = 2, it is TwoNN."""
    T = np.sort(D, axis=1)[:, 1:K + 1]
    inverse = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)
    return 1 / inverse.mean()
