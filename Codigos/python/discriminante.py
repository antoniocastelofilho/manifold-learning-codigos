import numpy as np


def discriminante(X, classe, d):
    """As d direções, nas colunas, que melhor separam as
    classes. Supõe D inversível (sem variáveis constantes)."""
    m = X.mean(axis=0)
    n = X.shape[1]
    D, E = np.zeros((n, n)), np.zeros((n, n))
    for c in np.unique(classe):
        Y = X[classe == c]
        D += (Y - Y.mean(axis=0)).T @ (Y - Y.mean(axis=0))
        E += len(Y) * np.outer(Y.mean(axis=0) - m, Y.mean(axis=0) - m)
    L = np.linalg.inv(np.linalg.cholesky(D))
    lam, W = np.linalg.eigh(L @ E @ L.T)
    return L.T @ W[:, ::-1][:, :d]
