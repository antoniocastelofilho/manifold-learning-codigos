"""Ferramentas do capítulo 10 que não estão impressas no livro."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from malha import arestas


def indexada(C):
    """Vértices P e triângulos T de um complexo do arquivo malha com m = 2.
    Cada polígono é dividido a partir do centro; os triângulos já prontos ficam inteiros."""
    A, f = arestas(C), C["celulas"][2]
    f = f[A[f[:, 1], 0] >= 0]
    n = np.bincount(f[:, 0], minlength=C["num"][2])
    X = C["P"]
    c = np.stack([np.bincount(f[:, 0], X[A[f[:, 1]]][:, :, j].mean(1), C["num"][2]) for j in range(X.shape[1])], 1) / np.maximum(n, 1)[:, None]
    tri = n == 3
    g = f[~tri[f[:, 0]]]
    T = np.c_[A[g[:, 1]], len(X) + g[:, 0]]
    h = f[tri[f[:, 0]]]
    h = h[np.argsort(h[:, 0], kind="stable")]
    B = A[h[:, 1]].reshape(-1, 6)
    if len(B):
        B = np.sort(B, 1)[:, ::2]
        T = np.r_[T, B]
    u, T = np.unique(T, return_inverse=True)
    return np.r_[X, c][u], T.reshape(-1, 3)


def pesos(x, P, T, projeta):
    """Matriz que leva os valores nos vértices aos valores nos dados x, projetados na superfície."""
    y, t, lam = projeta(x, P[T])
    q = len(x)
    return y, sp.csr_matrix((lam.ravel(), (np.repeat(np.arange(q), 3), T[t].ravel())), shape=(q, len(P)))


def arestas_da_malha(P, T):
    """Grafo das arestas, com os comprimentos."""
    I, J = np.r_[T[:, 0], T[:, 1], T[:, 2]], np.r_[T[:, 1], T[:, 2], T[:, 0]]
    a, b = np.unique(np.sort(np.c_[I, J], 1), axis=0).T
    return sp.csr_matrix((np.linalg.norm(P[a] - P[b], axis=1), (a, b)), shape=(len(P),) * 2)
