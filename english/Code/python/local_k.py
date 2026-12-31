import numpy as np


def monomials(U):
    """1, the variables and their products two by two."""
    m = U.shape[1]
    i, j = np.triu_indices(m)
    one = np.ones((len(U), 1))
    return np.hstack([one, U, U[:, i] * U[:, j]])


def local_function(X, w, m, R, degree=2):
    """Frames T and N and coefficients of g, from the data
    X in the support, of radius R, and their weights w."""
    p = w @ X / w.sum()
    Y = X - p
    V = np.linalg.eigh((Y.T * w) @ Y)[1][:, ::-1]
    T, N = V[:, :m], V[:, m:]
    B = monomials(Y @ T / R)
    if degree == 1:
        B[:, m + 1:] = 0
    r = np.sqrt(w)[:, None]
    a = np.linalg.lstsq(B * r, Y @ N * r, rcond=None)[0]
    return p, T, N, a


def local_value(x, p, T, N, a, R):
    """f(x) = N^T (x - p) - g(T^T (x - p)), in R^k."""
    Y = x - p
    return Y @ N - monomials(Y @ T / R) @ a
