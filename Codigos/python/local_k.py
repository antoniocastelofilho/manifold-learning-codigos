import numpy as np


def monomios(U):
    """1, as variáveis e os seus produtos dois a dois."""
    m = U.shape[1]
    i, j = np.triu_indices(m)
    um = np.ones((len(U), 1))
    return np.hstack([um, U, U[:, i] * U[:, j]])


def funcao_local(X, w, m, R, grau=2):
    """Referenciais T e N e coeficientes de g, com os
    dados X do suporte, de raio R, e os seus pesos w."""
    p = w @ X / w.sum()
    Y = X - p
    V = np.linalg.eigh((Y.T * w) @ Y)[1][:, ::-1]
    T, N = V[:, :m], V[:, m:]
    B = monomios(Y @ T / R)
    if grau == 1:
        B[:, m + 1:] = 0
    r = np.sqrt(w)[:, None]
    a = np.linalg.lstsq(B * r, Y @ N * r, rcond=None)[0]
    return p, T, N, a


def valor_local(x, p, T, N, a, R):
    """f(x) = N^T (x - p) - g(T^T (x - p)), em R^k."""
    Y = x - p
    return Y @ N - monomios(Y @ T / R) @ a
