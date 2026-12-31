"""Ferramentas do capítulo 9 que não estão impressas no livro."""
import numpy as np


def faces(C):
    """Lista de faces e dimensões de um complexo do arquivo malha, como pede o arquivo homologia."""
    ini = np.r_[0, np.cumsum(C["num"])]
    F = [[] for _ in range(ini[-1])]
    for j in range(1, len(C["num"])):
        for a, b in C["celulas"][j].tolist():
            F[ini[j] + a].append(ini[j - 1] + b)
    return F, np.repeat(np.arange(len(C["num"])), C["num"])


def espalha(X, q, r):
    """Escolhe q dados, cada um o mais longe possível dos já escolhidos. Devolve também o raio da cobertura."""
    i = [int(r.integers(len(X)))]
    d = np.linalg.norm(X - X[i[0]], axis=1)
    for _ in range(q - 1):
        i.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(X - X[i[-1]], axis=1))
    return np.array(i), d.max()


def fecha(T):
    """Todas as faces de uma lista de simplexos, por dimensão, com os vértices em ordem."""
    m = len(T[0]) - 1
    S = [None] * m + [sorted({tuple(sorted(int(a) for a in t)) for t in T})]
    for j in range(m, 0, -1):
        S[j - 1] = sorted({s[:i] + s[i + 1:] for s in S[j] for i in range(j + 1)})
    return S


def bordo_com_sinal(S, j):
    """Matriz real do operador bordo, da dimensão j para a j-1."""
    n = {s: a for a, s in enumerate(S[j - 1])}
    D = np.zeros((len(S[j - 1]), len(S[j])))
    for b, s in enumerate(S[j]):
        for i in range(j + 1):
            D[n[s[:i] + s[i + 1:]], b] = (-1)**i
    return D


def betti_real(S):
    r = [0] + [np.linalg.matrix_rank(bordo_com_sinal(S, j)) for j in range(1, len(S))] + [0]
    return [len(S[j]) - r[j] - r[j + 1] for j in range(len(S))]


def quadrado(p, q, vira):
    """Triângulos do quadrado p x q com lados opostos colados: toro (vira=False) ou garrafa de Klein."""
    def v(i, j):
        if i == p:
            i, j = 0, (-j if vira else j)
        return i * q + j % q
    return [t for i in range(p) for j in range(q) for t in ((v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i, j + 1), v(i + 1, j + 1)))]


def laplaciano_persistente(Sa, Sb, j, tol=1e-9):
    """Laplaciano de Hodge persistente de dimensão j, para complexos Sa contido em Sb."""
    na = {s: a for a, s in enumerate(Sa[j])}
    L = np.zeros((len(na),) * 2)
    if j > 0:
        D = bordo_com_sinal(Sa, j)
        L += D.T @ D
    if j + 1 < len(Sb) and Sb[j + 1]:
        D = bordo_com_sinal(Sb, j + 1)
        dentro = np.array([s in na for s in Sb[j]])
        U, s, V = np.linalg.svd(D[~dentro]) if (~dentro).any() else (None, np.zeros(0), np.eye(D.shape[1]))
        W = V[np.sum(s > tol):].T
        B = np.zeros((len(na), W.shape[1]))
        B[[na[c] for c, k in zip(Sb[j], dentro) if k]] = (D @ W)[dentro]
        L += B @ B.T
    return L
