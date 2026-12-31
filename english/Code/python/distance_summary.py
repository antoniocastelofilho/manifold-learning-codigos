import numpy as np


def distance_summary(D):
    """Relative variation of the distances and median of
    the nearest-neighbor distance over the mean."""
    d = D[np.triu_indices(len(D), 1)]
    V = D + np.diag(np.full(len(D), np.inf))
    neighbor = np.median(V.min(axis=1))
    return d.std() / d.mean(), neighbor / d.mean()
