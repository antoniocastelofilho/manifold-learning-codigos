import numpy as np


def kernel(x, c):
    """phi(z) = |z|^3, with z = x - c, its gradient
    and the matrix of second derivatives."""
    z = x[:, None] - c[None]
    r = np.linalg.norm(z, axis=2)
    s = np.where(r > 0, r, 1)
    zz = z[..., None] * z[..., None, :]
    H = 3 * (r[..., None, None] * np.eye(x.shape[1])
             + zz / s[..., None, None])
    return r**3, 3 * r[..., None] * z, H


def hermite(X, N):
    """Coefficients a, b, c, e of f with f(x_j) = 0 and
    gradient N_j at each x_j."""
    q, n = X.shape
    f, g, H = kernel(X, X)
    A = np.zeros(((q + 1) * (n + 1),) * 2)
    m = q * (n + 1)
    A[:q, :q] = f
    A[:q, q:m] = -g.reshape(q, q * n)
    g = g.transpose(0, 2, 1)
    A[q:m, :q] = g.reshape(q * n, q)
    H = H.transpose(0, 2, 1, 3)
    A[q:m, q:m] = -H.reshape(q * n, q * n)
    A[:q, m], A[:q, m + 1:] = 1, X
    A[q:m, m + 1:] = np.tile(np.eye(n), (q, 1))
    A[m:, :m] = A[:m, m:].T
    b = np.r_[np.zeros(q), N.ravel(), np.zeros(n + 1)]
    y = np.linalg.solve(A, b)
    return y[:q], y[q:m].reshape(q, n), y[m], y[m + 1:]


def evaluate_hermite(x, X, coef):
    a, b, c, e = coef
    f, g, _ = kernel(x, X)
    return f @ a - np.sum(g * b, axis=(1, 2)) + c + x @ e
