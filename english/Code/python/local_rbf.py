"""Radial correction of the local height: quadric plus a radial
basis function, with or without slopes (Hermite data)."""
import numpy as np
from hermite import kernel
from partition import monomials, weight


def centers(U, M):
    """M well-spread points: the next one is the farthest from the previous ones."""
    i = [int(np.argmin(np.sum((U - U.mean(0))**2, 1)))]
    d = np.sum((U - U[i[0]])**2, 1)
    for _ in range(min(M, len(U)) - 1):
        i.append(int(np.argmax(d))); d = np.minimum(d, np.sum((U - U[i[-1]])**2, 1))
    return U[i]


def base(U, C, herm):
    """Values and derivatives, at U, of the radial basis with centers C. The columns are
    phi(u - c) and, in the Hermite case, the derivatives -d_l phi(u - c)."""
    f, g, H = kernel(U, C); q, M, m = g.shape
    V, D = f, g.transpose(0, 2, 1)
    if herm:
        V = np.hstack([V, -g.reshape(q, M * m)])
        D = np.concatenate([D, -H.transpose(0, 2, 1, 3).reshape(q, m, M * m)], 2)
    return V, D


def dmonomials(U):
    """Derivatives of the monomials of degree up to 2, by central differences, exact in that degree."""
    return np.stack([(monomials(U + e / 2, 2) - monomials(U - e / 2, 2)) for e in np.eye(U.shape[1])], 1)


def fit_rbf(X, N, c, R, M=16, lam=1e-6, herm=False):
    """Part (c, R, function). N: normals, used in the frame and, if herm, in the slopes."""
    t = np.linalg.norm(X - c, axis=1) / R
    X, N, w = X[t < 1], N[t < 1], weight(t[t < 1]); w = w / w.sum()
    p = w @ X; E = np.linalg.svd((w @ N)[None])[2]; E[0] *= np.sign(E[0] @ (w @ N))
    Y = (X - p) @ E.T; U, v = Y[:, 1:] / R, Y[:, 0] / R; m = U.shape[1]; r = np.sqrt(w)
    C = centers(U, M); V, D = base(U, C, herm); Q, dQ = monomials(U, 2), dmonomials(U)
    Kc, Dc = base(C, C, herm)
    if herm:
        Kc = np.vstack([Kc, Dc.transpose(1, 0, 2).reshape(m, len(C), -1).transpose(1, 0, 2).reshape(len(C) * m, -1)])
    P = np.c_[np.ones(len(C)), C]
    if herm:
        P = np.vstack([P, np.tile(np.c_[np.zeros((m, 1)), np.eye(m)], (len(C), 1))])
    Z = np.linalg.svd(P.T)[2][m + 1:].T
    A, b = [np.hstack([Q, V @ Z]) * r[:, None]], [v * r]
    if herm:
        n = N @ E.T; J = -n[:, 1:] / np.where(np.abs(n[:, :1]) > 1e-3, n[:, :1], 1); r = r * np.maximum(n[:, 0], 0)**2  # trusts tilted normals less
        for l in range(m):
            A.append(np.hstack([dQ[:, l], D[:, l] @ Z]) * r[:, None]); b.append(J[:, l] * r)
    A, b = np.vstack(A), np.concatenate(b)
    S = np.zeros((A.shape[1],) * 2); k = Q.shape[1]; S[k:, k:] = Z.T @ Kc @ Z
    y = np.linalg.solve(A.T @ A + lam * S + 1e-13 * np.eye(len(S)), A.T @ b); aq, g = y[:k], Z @ y[k:]

    def f(x):
        Y = (x - p) @ E.T; U = Y[:, 1:] / R
        return Y[:, 0] - R * (monomials(U, 2) @ aq + base(U, C, herm)[0] @ g)
    return c, R, f


def shifted_rbf(X, N, e):
    """Interpolation with phi(r) = r^3 and the values 0, e, -e at the data and at the shifted points."""
    q, n = X.shape; Y = np.r_[X, X + e * N, X - e * N]; b = np.r_[np.zeros(q), np.full(q, e), np.full(q, -e), np.zeros(n + 1)]
    P = np.c_[np.ones(3 * q), Y]; D = np.linalg.norm(Y[:, None] - Y, axis=2)**3
    y = np.linalg.solve(np.block([[D, P], [P.T, np.zeros((n + 1, n + 1))]]), b)
    return lambda x: np.linalg.norm(x[:, None] - Y, axis=2)**3 @ y[:3 * q] + np.c_[np.ones(len(x)), x] @ y[3 * q:]


def evaluate_parts(parts, x):
    """Partition of unity with arbitrary local functions."""
    s, t = np.zeros(len(x)), np.zeros(len(x))
    for c, R, f in parts:
        d = np.linalg.norm(x - c, axis=1) / R; i = np.nonzero(d < 1)[0]
        if len(i):
            w = weight(d[i]); s[i] += w * f(x[i]); t[i] += w
    return s / np.where(t > 0, t, np.nan)
