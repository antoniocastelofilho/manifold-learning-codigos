import numpy as np
from scipy.sparse.linalg import splu
from cotangentes import cotangentes


def gradiente(P, T, f):
    """Gradiente de f em cada triângulo, em R^n."""
    E = P[T[:, 1:]] - P[T[:, :1]]
    d = f[T[:, 1:]] - f[T[:, :1]]
    G = E @ E.transpose(0, 2, 1) + 1e-15 * np.eye(2)
    c = np.linalg.solve(G, d[:, :, None])
    return np.sum(c * E, axis=1), E, G


def distancia(P, T, i, c=32):
    """Distância na superfície ao vértice i."""
    L, M = cotangentes(P, T)
    t = c * M.diagonal().sum() / len(T)
    u = np.zeros(len(P))
    u[i] = 1
    u = splu((M + t * L).tocsc()).solve(u)
    X, E, G = gradiente(P, T, u)
    X /= -np.linalg.norm(X, axis=1)[:, None] + 1e-300
    # b_j = integral de X . grad(função do vértice j)
    area = np.sqrt(np.linalg.det(G)) / 2
    g = np.linalg.solve(G, E @ X[:, :, None])[:, :, 0]
    b = np.zeros(len(P))
    for k in (0, 1):
        np.add.at(b, T[:, k + 1], area * g[:, k])
        np.add.at(b, T[:, 0], -area * g[:, k])
    livre = np.arange(len(P)) != i
    d = np.zeros(len(P))
    A = L[livre][:, livre].tocsc()
    d[livre] = splu(A).solve(b[livre])
    return d
