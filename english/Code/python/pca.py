import numpy as np


def pca(X, d):
    """Mean, d principal directions (in the rows),
    coordinates of the data and singular values."""
    mean = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mean,
                            full_matrices=False)
    return mean, Vt[:d], U[:, :d] * s[:d], s
