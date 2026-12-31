import numpy as np


def monomials(U, g):
    """Monomials of degree up to g in 1 or 2 variables."""
    if U.shape[1] == 1:
        return np.hstack([U**a for a in range(g + 1)])
    u, v = U.T
    P = [u**a * v**(s - a) for s in range(g + 1)
         for a in range(s + 1)]
    return np.stack(P, axis=1)


def weight(t):
    """Quadratic B-spline: it is 0 from t = 1 on."""
    return np.where(t < 1 / 3, 0.75 - (1.5 * t)**2,
                    0.5 * (1.5 * np.maximum(1 - t, 0))**2)


def fit(X, N, c, R, g):
    """Polynomial height of degree g over a plane, from
    the data in the ball with center c and radius R."""
    t = np.linalg.norm(X - c, axis=1) / R
    X, N, w = X[t < 1], N[t < 1], weight(t[t < 1])
    p = w @ X / w.sum()
    E = np.linalg.svd((w @ N)[None])[2]
    E[0] *= np.sign(E[0] @ (w @ N))
    Y = (X - p) @ E.T
    B, r = monomials(Y[:, 1:] / R, g), np.sqrt(w)
    a = np.linalg.lstsq(B * r[:, None], Y[:, 0] * r,
                        rcond=None)[0]
    return c, R, p, E, a, g


def evaluate(parts, x):
    """F(x): weighted mean of the local functions."""
    s, t = np.zeros(len(x)), np.zeros(len(x))
    for c, R, p, E, a, g in parts:
        d = np.linalg.norm(x - c, axis=1) / R
        i = np.nonzero(d < 1)[0]
        Y, w = (x[i] - p) @ E.T, weight(d[i])
        z = monomials(Y[:, 1:] / R, g) @ a
        s[i] += w * (Y[:, 0] - z)
        t[i] += w
    return s / np.where(t > 0, t, np.nan)
