import numpy as np


def matriz_lle(X, D, K, reg=1e-3):
    """Matriz M = (I - W)^T (I - W) do método LLE."""
    q = len(X)
    W = np.zeros((q, q))
    viz = np.argsort(D, axis=1)[:, 1:K + 1]
    for i in range(q):
        Y = X[viz[i]] - X[i]
        G = Y @ Y.T
        G += reg * np.trace(G) * np.eye(K)
        w = np.linalg.solve(G, np.ones(K))
        W[i, viz[i]] = w / w.sum()
    A = np.eye(q) - W
    return A.T @ A


def menores(M, d):
    """Autovetores dos menores autovalores, sem o constante."""
    lam, V = np.linalg.eigh(M)
    return V[:, 1:d + 1] * np.sqrt(len(M)), lam[1:d + 1]
