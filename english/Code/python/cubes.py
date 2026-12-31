"""Topology of a hypersurface F = 0 of R^n (k = 1) from the signs of F at the vertices.

    v, s = vertices_near(X, h, o)       vertices of the cubes near the data
    count_kuhn(v, s)                    cells of the zeros of the interpolant, in each dimension
    dual_surface(v, s)                  faces that separate opposite signs
    betti_cubes(Q)                      Betti numbers, modulo 2, of the complex of these faces

In the dual surface, each vertex of the mesh is the center of a cube. A face separates the
cubes of two neighboring vertices with opposite signs. A cube of any dimension is
written with integer coordinates: odd on the axes where it has a side, even on the others."""
import numpy as np
from numba import njit


def keys(v, lo, N):
    c = np.zeros(len(v), np.int64)
    for a in range(v.shape[1]):
        c = c * N + (v[:, a] - lo)
    return c


def vertices_near(X, h, o, layers=1):
    """Vertices of the cubes with data and of `layers` cubes around them."""
    n = X.shape[1]
    c = np.unique(np.floor((X - o) / h).astype(np.int64), axis=0)
    lo = c.min(0) - layers
    B = np.zeros(c.max(0) - lo + layers + 2, bool)
    B[tuple((c - lo).T)] = True
    for a in range(n):
        A = B.copy()
        for d in range(-layers, layers + 2):
            A |= np.roll(B, d, a)
        B = A
    return np.argwhere(B) + lo


def table(v, s):
    """Signs in a full box: 1, -1 or 0 (outside the domain)."""
    lo = v.min(0) - 1
    T = np.zeros(v.max(0) - lo + 2, np.int8)
    T[tuple((v - lo).T)] = s
    return T, lo


def count_kuhn(v, s):
    """How many simplices of each dimension of the Kuhn mesh have both signs, and how many
    of them have some vertex outside the domain (it should be zero)."""
    n = v.shape[1]
    T, lo = table(v, s)
    T = T.ravel()
    step = np.array([int(np.prod(np.array(table(v, s)[0].shape)[a + 1:])) for a in range(n)])
    i0 = (v - lo) @ step
    shift = np.array([sum(step[a] for a in range(n) if b >> a & 1) for b in range(2**n)])
    num, outside = np.zeros(n + 1, np.int64), 0

    def descend(b, plus, minus, hole, l):
        """Chains that go through the set b of axes already traveled."""
        nonlocal outside
        for t in range(b + 1, 2**n):
            if t & b == b:
                x = T[i0 + shift[t]]
                p, m, z = plus | (x > 0), minus | (x < 0), hole | (x == 0)
                num[l + 1] += np.sum(p & m & ~z)
                outside += int(np.sum(p & m & z))
                descend(t, p, m, z, l + 1)

    x = T[i0]
    descend(0, x > 0, x < 0, x == 0, 0)
    return num[1:], outside


def dual_surface(v, s):
    T, lo = table(v, s)
    Q = []
    for a in range(v.shape[1]):
        i = np.argwhere(np.take(T, range(T.shape[a] - 1), a) * np.take(T, range(1, T.shape[a]), a) == -1)
        q = 2 * i + 1
        q[:, a] += 1
        Q.append(q)
    return np.concatenate(Q)


@njit
def _rank(F, q, clear):
    """Reduction modulo 2 of the columns F (indices of faces, one row per column), with q faces.
    Returns the rank and the faces that are pivots. Skips the columns marked in clear."""
    owner = np.full(q, -1, np.int64)
    start = np.zeros(len(F), np.int64)
    length = np.zeros(len(F), np.int64)
    store = np.empty(1 << 20, np.int64)
    end, rank = 0, 0
    mark = np.zeros(q, np.bool_)
    for c in range(len(F)):
        if clear[c]:
            continue
        heap = [-int(f) for f in F[c]]
        for f in F[c]:
            mark[f] = not mark[f]
        # priority queue: the largest index first
        heap.sort()
        while heap:
            f = -heap[0]
            if not mark[f]:
                _pop(heap)
                continue
            d = owner[f]
            if d < 0:
                break
            for z in range(start[d], start[d] + length[d]):
                g = store[z]
                if mark[g]:
                    mark[g] = False
                else:
                    mark[g] = True
                    _push(heap, -g)
        if heap:
            p = -heap[0]
            owner[p] = c
            rank += 1
            start[c] = end
            for u in heap:
                if mark[-u]:
                    mark[-u] = False
                    if end == len(store):
                        new = np.empty(2 * len(store), np.int64)
                        new[:end] = store
                        store = new
                    store[end] = -u
                    end += 1
            length[c] = end - start[c]
    return rank, owner >= 0


@njit
def _push(p, x):
    p.append(x)
    i = len(p) - 1
    while i > 0:
        a = (i - 1) // 2
        if p[a] <= p[i]:
            break
        p[a], p[i] = p[i], p[a]
        i = a


@njit
def _pop(p):
    x = p.pop()
    if len(p) == 0:
        return
    p[0] = x
    i, q = 0, len(p)
    while True:
        a = 2 * i + 1
        if a >= q:
            break
        if a + 1 < q and p[a + 1] < p[a]:
            a += 1
        if p[i] <= p[a]:
            break
        p[a], p[i] = p[i], p[a]
        i = a


def betti_cubes(Q):
    """Q: cubes of the top dimension, with integer coordinates (odd = side)."""
    n, N = Q.shape[1], int(Q.max()) + 2
    m = int((Q[0] % 2).sum())
    cell, num, L = np.unique(keys(Q, 0, N)), [], []
    for d in range(m, 0, -1):
        num.append(len(cell))
        x = np.stack([(cell // N**(n - 1 - a)) % N for a in range(n)], 1)
        step = np.array([N**(n - 1 - a) for a in range(n)])
        e = np.argsort(-(x % 2), axis=1, kind="stable")[:, :d]
        f = np.concatenate([cell[:, None] - step[e], cell[:, None] + step[e]], 1)
        u, i = np.unique(f, return_inverse=True)
        L.append((i.reshape(f.shape), len(u)))
        cell = u
    num.append(len(cell))
    ranks, clear = [0], np.zeros(num[0], bool)
    for i, q in L:
        r, clear = _rank(i, q, clear)
        ranks.append(r)
    ranks.append(0)
    # num and ranks go from dimension m down to dimension 0
    b = [num[a] - ranks[a + 1] - ranks[a] for a in range(m + 1)]
    return b[::-1], num[::-1]
