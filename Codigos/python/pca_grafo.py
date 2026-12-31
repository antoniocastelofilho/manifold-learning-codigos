import numpy as np


def pca_grafo(A, L, gama, d):
    """PCA com a penalidade gama tr(Q^T L Q). A: dados
    centrados, um por linha. L: laplaciano de um grafo."""
    q = len(A)
    M = A @ A.T - gama * L
    M = M - 2 * np.abs(M).sum(axis=1).max() / q
    mu, Q = np.linalg.eigh(M)
    return Q[:, ::-1][:, :d], mu[::-1][:d]
