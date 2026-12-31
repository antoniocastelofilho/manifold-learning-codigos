import numpy as np


def dimension_pca(X, D, K, data=None):
    """Position of the largest gap in the PCA spectrum of the
    K neighbors of each point, or only of those in data."""
    if data is None:
        data = range(len(X))
    m = []
    for i in data:
        Y = X[np.argsort(D[i])[:K + 1]]
        s = np.linalg.svd(Y - Y.mean(axis=0),
                          compute_uv=False)
        s = s[:min(K, 15)] + 1e-12
        m.append(np.argmax(s[:-1] / s[1:]) + 1)
    return np.array(m)
