import numpy as np
from scipy.sparse.linalg import splu
from cotangents import cotangents


def gradient(P, T, f):
    """Gradient of f on each triangle, in R^n."""
    E = P[T[:, 1:]] - P[T[:, :1]]
    d = f[T[:, 1:]] - f[T[:, :1]]
    G = E @ E.transpose(0, 2, 1) + 1e-15 * np.eye(2)
    c = np.linalg.solve(G, d[:, :, None])
    return np.sum(c * E, axis=1), E, G


def distance(P, T, i, c=32):
    """Distance on the surface to vertex i."""
    L, M = cotangents(P, T)
    t = c * M.diagonal().sum() / len(T)
    u = np.zeros(len(P))
    u[i] = 1
    u = splu((M + t * L).tocsc()).solve(u)
    X, E, G = gradient(P, T, u)
    X /= -np.linalg.norm(X, axis=1)[:, None] + 1e-300
    # b_j = integral of X . grad(function of vertex j)
    area = np.sqrt(np.linalg.det(G)) / 2
    g = np.linalg.solve(G, E @ X[:, :, None])[:, :, 0]
    b = np.zeros(len(P))
    for k in (0, 1):
        np.add.at(b, T[:, k + 1], area * g[:, k])
        np.add.at(b, T[:, 0], -area * g[:, k])
    free = np.arange(len(P)) != i
    d = np.zeros(len(P))
    A = L[free][:, free].tocsc()
    d[free] = splu(A).solve(b[free])
    return d
