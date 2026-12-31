"""Adaptive partition of unity: splits the cube when there are two sheets or a large error."""
import numpy as np
from partition import fit, monomials


def coverage(X, c, R, E):
    """Measure of the box of the projected data over the measure of the projected support."""
    U = (X - c) @ E[1:].T; m = U.shape[1]
    return np.prod(np.ptp(U, axis=0)) / ({1: 2, 2: np.pi}[m] * R**m)


def coef(n, g):
    return monomials(np.zeros((1, n - 1)), g).shape[1]


def part(X, N, c, R, gmax=2, tests=True, threshold=0.8):
    """Local function, with the highest degree that the tests allow."""
    i = np.linalg.norm(X - c, axis=1) < R
    if not tests:
        return fit(X, N, c, R, gmax)
    n = X.shape[1]; E = np.linalg.svd(N[i].mean(0)[None])[2]; g = gmax
    while g > 1 and (i.sum() < 2 * coef(n, g) or coverage(X[i], c, R, E) < threshold):
        g -= 1
    if i.sum() < 2 * coef(n, g):
        d = np.linalg.norm(X - c, axis=1); R0 = np.sort(d)[2 * coef(n, 1)] * 1.01
        a = fit(X, N, c, max(R0, R), 1)
        return (c, R) + a[2:4] + (a[4] * np.r_[1, np.full(n - 1, R / max(R0, R))],) + a[5:]
    return fit(X, N, c, R, g)


def error(X, P):
    c, R, p, E, a, g = P; i = np.linalg.norm(X - c, axis=1) < R; Y = (X[i] - p) @ E.T
    return np.sqrt(np.mean((Y[:, 0] - monomials(Y[:, 1:] / R, g) @ a)**2))


def tree(X, N, c, h, tol, level, gmax=2):
    """List of parts. Cube with center c and side h; support of radius 0.75 sqrt(n) h."""
    n = X.shape[1]
    if not np.any(np.all(np.abs(X - c) <= h / 2, axis=1)):
        return []
    R = 0.75 * np.sqrt(n) * h; i = np.linalg.norm(X - c, axis=1) < R; P = None
    sheets = np.min(N[i] @ N[i].T) < 0
    if not sheets or level == 0:
        P = part(X, N, c, R, gmax)
    if level == 0 or (P is not None and error(X, P) <= tol):
        return [P]
    s = np.stack(np.meshgrid(*[[-0.25, 0.25]] * n), -1).reshape(-1, n) * h
    return [Q for e in s for Q in tree(X, N, c + e, h / 2, tol, level - 1, gmax)]
