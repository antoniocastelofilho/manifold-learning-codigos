import numpy as np


def discriminant(X, label, d):
    """The d directions, in the columns, that best separate the
    classes. Assumes D invertible (no constant variables)."""
    m = X.mean(axis=0)
    n = X.shape[1]
    D, E = np.zeros((n, n)), np.zeros((n, n))
    for c in np.unique(label):
        Y = X[label == c]
        D += (Y - Y.mean(axis=0)).T @ (Y - Y.mean(axis=0))
        E += len(Y) * np.outer(Y.mean(axis=0) - m, Y.mean(axis=0) - m)
    L = np.linalg.inv(np.linalg.cholesky(D))
    lam, W = np.linalg.eigh(L @ E @ L.T)
    return L.T @ W[:, ::-1][:, :d]
