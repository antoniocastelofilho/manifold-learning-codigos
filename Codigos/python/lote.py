import numpy as np
from scipy.spatial import cKDTree
from local_k import monomios
from particao import peso


def ajusta_lote(X, c, R, m, eps=1e-3):
    """Funções locais de grau 2 em todas as bolas de
    centros c e raio R, com uma só conta em bloco."""
    L = cKDTree(X).query_ball_point(c, R)
    n = np.array([len(l) for l in L])
    i = np.repeat(np.arange(len(c)), n)
    j = np.concatenate(L).astype(int)
    ini = np.r_[0, np.cumsum(n)[:-1]]
    w = peso(np.linalg.norm(X[j] - c[i], axis=1) / R)
    w = w[:, None]

    def soma(A, B):
        C = A[:, :, None] * B[:, None]
        return np.add.reduceat(C, ini)

    W = np.add.reduceat(w, ini)
    p = np.add.reduceat(w * X[j], ini) / W
    Y = X[j] - p[i]
    V = np.linalg.eigh(soma(w * Y, Y))[1][:, :, ::-1]
    Z = np.einsum("ea,eab->eb", Y, V[i])
    B = monomios(Z[:, :m] / R)
    A = soma(w * B, B)
    A += eps * W[:, None] * np.eye(A.shape[1])
    a = np.linalg.solve(A, soma(w * B, Z[:, m:]))
    return p, V[:, :, :m], V[:, :, m:], a
