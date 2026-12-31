"""Tools of Chapter 9 that are not printed in the book."""
import numpy as np


def faces(C):
    """List of faces and dimensions of a complex from the file mesh, as the file homology asks."""
    start = np.r_[0, np.cumsum(C["num"])]
    F = [[] for _ in range(start[-1])]
    for j in range(1, len(C["num"])):
        for a, b in C["cells"][j].tolist():
            F[start[j] + a].append(start[j - 1] + b)
    return F, np.repeat(np.arange(len(C["num"])), C["num"])


def spread(X, q, r):
    """Chooses q data points, each as far as possible from those already chosen. Also returns the covering radius."""
    i = [int(r.integers(len(X)))]
    d = np.linalg.norm(X - X[i[0]], axis=1)
    for _ in range(q - 1):
        i.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(X - X[i[-1]], axis=1))
    return np.array(i), d.max()


def close_up(T):
    """All the faces of a list of simplices, by dimension, with the vertices in order."""
    m = len(T[0]) - 1
    S = [None] * m + [sorted({tuple(sorted(int(a) for a in t)) for t in T})]
    for j in range(m, 0, -1):
        S[j - 1] = sorted({s[:i] + s[i + 1:] for s in S[j] for i in range(j + 1)})
    return S


def signed_boundary(S, j):
    """Real matrix of the boundary operator, from dimension j to j-1."""
    n = {s: a for a, s in enumerate(S[j - 1])}
    D = np.zeros((len(S[j - 1]), len(S[j])))
    for b, s in enumerate(S[j]):
        for i in range(j + 1):
            D[n[s[:i] + s[i + 1:]], b] = (-1)**i
    return D


def betti_real(S):
    r = [0] + [np.linalg.matrix_rank(signed_boundary(S, j)) for j in range(1, len(S))] + [0]
    return [len(S[j]) - r[j] - r[j + 1] for j in range(len(S))]


def square(p, q, flip):
    """Triangles of the p x q square with opposite sides glued: torus (flip=False) or Klein bottle."""
    def v(i, j):
        if i == p:
            i, j = 0, (-j if flip else j)
        return i * q + j % q
    return [t for i in range(p) for j in range(q) for t in ((v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i, j + 1), v(i + 1, j + 1)))]


def persistent_laplacian(Sa, Sb, j, tol=1e-9):
    """Persistent Hodge Laplacian of dimension j, for complexes Sa contained in Sb."""
    na = {s: a for a, s in enumerate(Sa[j])}
    L = np.zeros((len(na),) * 2)
    if j > 0:
        D = signed_boundary(Sa, j)
        L += D.T @ D
    if j + 1 < len(Sb) and Sb[j + 1]:
        D = signed_boundary(Sb, j + 1)
        inside = np.array([s in na for s in Sb[j]])
        U, s, V = np.linalg.svd(D[~inside]) if (~inside).any() else (None, np.zeros(0), np.eye(D.shape[1]))
        W = V[np.sum(s > tol):].T
        B = np.zeros((len(na), W.shape[1]))
        B[[na[c] for c, k in zip(Sb[j], inside) if k]] = (D @ W)[inside]
        L += B @ B.T
    return L
