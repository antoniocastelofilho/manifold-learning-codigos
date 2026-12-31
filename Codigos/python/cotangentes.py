import numpy as np
import scipy.sparse as sp


def cotangentes(P, T):
    """Matrizes da energia, L, e das áreas, M, de uma
    malha de R^n. As linhas de P são os vértices, e as
    de T, os três vértices de cada triângulo."""
    q, I, J, W, a = len(P), [], [], [], np.zeros(len(P))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = P[T[:, i]] - P[T[:, k]]
        v = P[T[:, j]] - P[T[:, k]]
        uv = np.sum(u * v, 1)
        uu, vv = np.sum(u * u, 1), np.sum(v * v, 1)
        dobro = np.sqrt(np.maximum(uu * vv - uv**2, 1e-30))
        I, J = I + [T[:, i]], J + [T[:, j]]
        W.append(uv / dobro / 2)
        np.add.at(a, T[:, k], dobro / 6)
    I, J, W = map(np.concatenate, (I, J, W))
    W = sp.csr_matrix((W, (I, J)), shape=(q, q))
    W = W + W.T
    return sp.diags(np.ravel(W.sum(1))) - W, sp.diags(a)
