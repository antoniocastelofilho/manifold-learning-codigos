import numpy as np
from scipy.spatial import cKDTree
from local_k import monomials
from partition import weight


def fit_batch(X, c, R, m, eps=1e-3):
    """Local functions of degree 2 on all the balls with
    centers c and radius R, in a single block computation."""
    L = cKDTree(X).query_ball_point(c, R)
    n = np.array([len(l) for l in L])
    i = np.repeat(np.arange(len(c)), n)
    j = np.concatenate(L).astype(int)
    start = np.r_[0, np.cumsum(n)[:-1]]
    w = weight(np.linalg.norm(X[j] - c[i], axis=1) / R)
    w = w[:, None]

    def add_up(A, B):
        C = A[:, :, None] * B[:, None]
        return np.add.reduceat(C, start)

    W = np.add.reduceat(w, start)
    p = np.add.reduceat(w * X[j], start) / W
    Y = X[j] - p[i]
    V = np.linalg.eigh(add_up(w * Y, Y))[1][:, :, ::-1]
    Z = np.einsum("ea,eab->eb", Y, V[i])
    B = monomials(Z[:, :m] / R)
    A = add_up(w * B, B)
    A += eps * W[:, None] * np.eye(A.shape[1])
    a = np.linalg.solve(A, add_up(w * B, Z[:, m:]))
    return p, V[:, :, :m], V[:, :, m:], a
