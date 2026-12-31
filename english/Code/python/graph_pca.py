import numpy as np


def graph_pca(A, L, gamma, d):
    """PCA with the penalty gamma tr(Q^T L Q). A: centered
    data, one per row. L: Laplacian of a graph."""
    q = len(A)
    M = A @ A.T - gamma * L
    M = M - 2 * np.abs(M).sum(axis=1).max() / q
    mu, Q = np.linalg.eigh(M)
    return Q[:, ::-1][:, :d], mu[::-1][:d]
