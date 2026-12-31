import numpy as np


def lle_matrix(X, D, K, reg=1e-3):
    """Matrix M = (I - W)^T (I - W) of the LLE method."""
    q = len(X)
    W = np.zeros((q, q))
    nbr = np.argsort(D, axis=1)[:, 1:K + 1]
    for i in range(q):
        Y = X[nbr[i]] - X[i]
        G = Y @ Y.T
        G += reg * np.trace(G) * np.eye(K)
        w = np.linalg.solve(G, np.ones(K))
        W[i, nbr[i]] = w / w.sum()
    A = np.eye(q) - W
    return A.T @ A


def smallest(M, d):
    """Eigenvectors of the smallest eigenvalues, without the constant one."""
    lam, V = np.linalg.eigh(M)
    return V[:, 1:d + 1] * np.sqrt(len(M)), lam[1:d + 1]
