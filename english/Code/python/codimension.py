"""Reconstruction in any codimension, with all the supports in arrays.

    P = build(X, m, h)               local functions, with the robustness tests
    rotate(P, align(...))            changes the normal bases
    F(P, x), to_zeros(P, x)          the glued function and the projection onto its zeros
    section(P, x), section_to_zeros  the same without aligned frames
    synchronize(P)                   frames chosen all at the same time"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import bsr_matrix, diags
from scipy.sparse.linalg import eigsh
from local_k import monomials, local_function
from partition import weight


def coefficients(m, degree):
    return 1 + m if degree == 1 else (m + 1) * (m + 2) // 2


def build(X, m, h, degree=2, factor=0.75):
    """Supports on cubes of side h with data. Uses degree 1 if there are fewer than three
    points per coefficient and enlarges the set of data if there are too few even for that.
    P["plane"] is the ratio lambda_{m+1} / lambda_m of the flatness test."""
    n = X.shape[1]
    c = (np.unique(np.floor(X / h).astype(int), axis=0) + 0.5) * h
    R, kdtree = factor * np.sqrt(n) * h, cKDTree(X)
    L, degrees, plane = [], [], []
    for a, i in zip(c, kdtree.query_ball_point(c, R)):
        w = weight(np.linalg.norm(X[i] - a, axis=1) / R)
        g = degree
        if len(i) < 3 * coefficients(m, 2):
            g = 1
        if len(i) < 3 * coefficients(m, 1):
            d, i = kdtree.query(a, 3 * coefficients(m, 1))
            w = weight(d / (1.2 * d.max()))
        L.append(local_function(X[i], w, m, R, g))
        Y = (X[i] - L[-1][0]) * np.sqrt(w)[:, None]
        s = np.linalg.svd(Y, compute_uv=False)**2
        plane.append(s[m] / s[m - 1])
        degrees.append(g)
    p, T, N, a = (np.stack(z) for z in zip(*L))
    return dict(c=c, R=R, p=p, T=T, N=N, a=a, m=m, h=h, degree=np.array(degrees), plane=np.array(plane))


def overlapping(P):
    """Pairs of supports whose centers are less than 1.4 R apart (enough to
    connect cubes that touch only at a vertex), and the list of neighbors."""
    E = cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray")
    V = [[] for _ in P["c"]]
    for i, j in E:
        V[i].append(j)
        V[j].append(i)
    return E, V


def rotate(P, O):
    O = np.stack(O)
    return dict(P, N=P["N"] @ O, a=P["a"] @ O)


def agreement(P, E):
    """Smallest value of w.(N_i^T N_j)w with |w| = 1, for each pair in E."""
    S = np.einsum("eai,eaj->eij", P["N"][E[:, 0]], P["N"][E[:, 1]])
    return np.linalg.eigvalsh((S + S.transpose(0, 2, 1)) / 2)[:, 0]


def pairs(P, x):
    L = cKDTree(P["c"]).query_ball_point(x, P["R"])
    i = np.repeat(np.arange(len(x)), [len(l) for l in L])
    j = np.concatenate([np.array(l, int) for l in L])
    w = weight(np.linalg.norm(x[i] - P["c"][j], axis=1) / P["R"])
    s = np.bincount(i, w, len(x))
    return i, j, w / s[i], s > 0


def local_values(P, x, i, j):
    """Values of the local functions and their derivatives, at the pairs (i, j)."""
    Y, R, m = x[i] - P["p"][j], P["R"], P["m"]
    u = np.einsum("ea,eab->eb", Y, P["T"][j]) / R
    f = np.einsum("ea,eab->eb", Y, P["N"][j]) - np.einsum("ea,eab->eb", monomials(u), P["a"][j])
    a = P["a"][j]
    r, s = np.triu_indices(m)
    G = a[:, 1:m + 1].copy()
    for l, (b, c) in enumerate(zip(r, s)):
        G[:, b] += u[:, [c]] * a[:, m + 1 + l]
        G[:, c] += u[:, [b]] * a[:, m + 1 + l]
    D = P["N"][j].transpose(0, 2, 1) - np.einsum("eak,ena->ekn", G / R, P["T"][j])
    return f, D


def add_up(i, z, q):
    s = np.zeros((q,) + z.shape[1:])
    np.add.at(s, i, z)
    return s


def F(P, x, derivative=False):
    """F(x), and the mean of the derivatives of the local functions, which is DF at the
    points where they coincide."""
    i, j, w, ok = pairs(P, x)
    f, D = local_values(P, x, i, j)
    v = add_up(i, w[:, None] * f, len(x))
    v[~ok] = np.nan
    return (v, add_up(i, w[:, None, None] * D, len(x))) if derivative else v


def to_zeros(P, x, steps=12):
    """Projects x onto the zeros of F by steps x - DF^+ F. Also returns |F| at the end."""
    x = x.copy()
    for _ in range(steps):
        v, D = F(P, x, True)
        k = np.isfinite(v[:, 0])
        d = np.einsum("eak,ek->ea", np.linalg.pinv(D[k], rcond=1e-6), v[k])
        x[k] -= d * np.minimum(1, P["h"] / (np.linalg.norm(d, axis=1)[:, None] + 1e-30))
        x[~k] = np.nan
        x[~k] = 1e6
    r = np.linalg.norm(F(P, x), axis=1)
    x[~np.isfinite(r)] = np.nan
    return x, r


def section(P, x, together=False):
    """Pi(x) V(x), where V is the mean of the vectors N_i f_i(x) and Pi(x) projects onto the
    k principal directions of the mean of the matrices N_i N_i^T. It does not depend on the
    bases. With together=True, returns Pi V and the entries of Pi, as the file mesh asks."""
    i, j, w, ok = pairs(P, x)
    f, _ = local_values(P, x, i, j)
    N = P["N"][j]
    V = add_up(i, w[:, None] * np.einsum("eab,eb->ea", N, f), len(x))
    A = add_up(i, w[:, None, None] * np.einsum("eab,ecb->eac", N, N), len(x))
    k = N.shape[2]
    s, U = np.linalg.eigh(A)
    U = U[:, :, -k:]
    v = np.einsum("eab,ecb,ec->ea", U, U, V)
    v[~ok] = np.nan
    if together:
        return np.c_[v, np.einsum("eab,ecb->eac", U, U).reshape(len(x), -1)]
    return v, s[:, -k] - s[:, -k - 1]


def section_to_zeros(P, x, steps=20):
    x = x.copy()
    for _ in range(steps):
        v = section(P, x)[0]
        k = np.isfinite(v[:, 0])
        x[k] -= v[k]
        x[~k] = 1e6
    v, s = section(P, x)
    x[~np.isfinite(v[:, 0])] = np.nan
    return x, np.linalg.norm(v, axis=1), s


def synchronize(P, E):
    """Matrices O[i] that make small the sum of |N_i O_i - N_j O_j|^2 over the pairs, by the
    first k eigenvectors of the normalized matrix of the blocks N_i^T N_j."""
    r, k = len(P["c"]), P["N"].shape[2]
    S = np.einsum("eai,eaj->eij", P["N"][E[:, 0]], P["N"][E[:, 1]])
    U, _, V = np.linalg.svd(S)
    S = U @ V
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
    B = np.concatenate([S, S.transpose(0, 2, 1)])
    o = np.lexsort((j, i))
    ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=r))]
    M = bsr_matrix((B[o], j[o], ptr), shape=(r * k, r * k)).tocsr()
    d = diags(np.repeat(1 / np.sqrt(np.maximum(np.bincount(i, minlength=r), 1)), k))
    M = d @ M @ d
    # repeated eigenvalues: full matrix if possible; if not, ask for extra pairs
    if r * k <= 2000:
        w, Z = np.linalg.eigh(M.toarray())
    else:
        v0 = np.random.default_rng(0).normal(size=r * k)
        w, Z = eigsh(M, k=3 * k + 4, ncv=100, which="LA", v0=v0)
    w, Z = w[-k:], Z[:, -k:]
    U, _, V = np.linalg.svd((d @ Z).reshape(r, k, k))
    return list(U @ V), w[::-1]
