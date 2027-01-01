"""Continuation on the Kuhn triangulation, with block operations.

    M = Mesh(F, n, k, h)      F takes the points (q, n) and returns (q, k), with nan outside the domain
    C = M.traverse(x)         complex of the zeros of the interpolant, starting from the points x
C["P"]: vertices; C["cells"][j]: pairs (cell, face) for the cells of dimension j;
C["num"]: how many there are in each dimension. With section=True, F returns (q, n + n*n): the
vector Pi V and the projection Pi of Chapter 7, and each simplex chooses its own basis."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree


def types(n, l):
    """Lists of l disjoint nonempty sets of axes, as bit masks."""
    if l == 0:
        return [()]
    return [t + (s,) for t in types(n, l - 1) for s in range(1, 2**n) if all(s & u == 0 for u in t)]


class Mesh:
    def __init__(self, F, n, k, h, section=False, origin=0.3819):
        self.F, self.n, self.k, self.h, self.section = F, n, k, h, section
        self.bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        self.T = [types(n, l) for l in range(n + 1)]
        self.I = [{t: i for i, t in enumerate(T)} for T in self.T]
        self.N = N = min(1000, int((4e18 / max(map(len, self.T)))**(1 / n)))
        self.key = N**np.arange(n)[::-1]
        self.vk, self.vv = np.zeros(0, np.int64), None
        self.tab = {}
        # shifts the mesh, so that symmetric data do not fall on its vertices
        self.o = origin * h * np.sqrt(np.arange(2, n + 2))

    # a simplex is (number of the first vertex) * (number of types) + type
    def code(self, v, t, l):
        return ((v + self.N // 2) @ self.key) * len(self.T[l]) + t

    def unpack(self, c, l):
        a, t = np.divmod(c, len(self.T[l]))
        v = np.stack([(a // z) % self.N for z in self.key], 1) - self.N // 2
        return v, t

    def table(self, l, up):
        """For each type of dimension l, the faces (up=False) or the simplices above."""
        if (l, up) in self.tab:
            return self.tab[l, up]
        L = []
        for t in self.T[l]:
            if up:
                r = [(0, t[:i] + (s, b & ~s) + t[i + 1:]) for i, b in enumerate(t) for s in range(1, b) if s & ~b == 0]
                free = (2**self.n - 1) & ~sum(t)
                for s in range(1, 2**self.n):
                    if s & ~free == 0:
                        r += [(-s, (s,) + t), (0, t + (s,))]
            else:
                r = [(t[0], t[1:])] + [(0, t[:i] + (t[i] | t[i + 1],) + t[i + 2:]) for i in range(l - 1)] + [(0, t[:-1])]
            L.append(r)
        d = l + 1 if up else l - 1
        start = np.r_[0, np.cumsum([len(r) for r in L])]
        shift = np.array([np.sign(a) * self.bits[abs(a)] for r in L for a, _ in r]).reshape(-1, self.n)
        self.tab[l, up] = start, shift, np.array([self.I[d][b] for r in L for _, b in r])
        return self.tab[l, up]

    def neighbors(self, c, l, up):
        """Faces, or simplices above, of each c: indices in c and codes."""
        start, shift, tp = self.table(l, up)
        v, t = self.unpack(c, l)
        q = start[t + 1] - start[t]
        i = np.repeat(np.arange(len(c)), q)
        j = np.arange(len(i)) - np.repeat(np.cumsum(q) - q, q) + start[t][i]
        return i, self.code(v[i] + shift[j], tp[j], l + 1 if up else l - 1)

    def vertices(self, c, l):
        v, t = self.unpack(c, l)
        inc = np.zeros((len(self.T[l]), l + 1, self.n), int)
        for a, b in enumerate(self.T[l]):
            for i, s in enumerate(b):
                inc[a, i + 1] = inc[a, i] + self.bits[s]
        return v[:, None] + inc[t]

    def values(self, V):
        """F at the vertices, computed only once at each one."""
        c = (V.reshape(-1, self.n) + self.N // 2) @ self.key
        u = np.unique(c)
        new = u[~np.isin(u, self.vk)]
        if len(new):
            x = self.unpack(new, 0)[0] * self.h + self.o
            y = np.concatenate([self.F(x[a:a + 20000]) for a in range(0, len(x), 20000)])
            k, y = np.r_[self.vk, new], y if self.vv is None else np.r_[self.vv, y]
            o = np.argsort(k)
            self.vk, self.vv = k[o], y[o]
        return self.vv[np.searchsorted(self.vk, c)].reshape(V.shape[:2] + (-1,))

    def barycentric(self, y):
        """Zero of the interpolant on the plane of each simplex; -1 if the system is singular."""
        A = np.concatenate([np.ones(y.shape[:2] + (1,)), y], 2).transpose(0, 2, 1)
        bad = np.abs(np.linalg.det(A)) <= 1e-12 * np.prod(np.linalg.norm(A, axis=2), axis=1)
        A[bad] = np.eye(self.k + 1)
        b = np.zeros((len(A), self.k + 1, 1))
        b[:, 0] = 1
        lam = np.linalg.solve(A, b)[:, :, 0]
        lam[bad] = -1
        return lam

    def section_zeros(self, v, Pi, steps=8):
        """Zero of P(x) V_h(x), where P(x) projects onto the k principal directions of the
        interpolant of Pi at x. The basis used depends only on the point x, and so two
        neighboring simplices agree on their common face."""
        lam = np.full(v.shape[:2], 1 / (self.k + 1))
        left = np.arange(len(v))
        for _ in range(steps):
            c = np.clip(lam[left], 0, None)
            c /= np.maximum(c.sum(1), 1e-300)[:, None]
            c[c.sum(1) < 0.5] = 1 / (self.k + 1)
            M = np.einsum("ev,evq->eq", c, Pi[left]).reshape(-1, self.n, self.n)
            U = np.linalg.eigh(M)[1][:, :, -self.k:]
            new = self.barycentric(np.einsum("evn,enk->evk", v[left], U))
            moved = np.abs(new - lam[left]).max(1) > 1e-10
            lam[left] = new
            # far from the simplex there is no need to go on
            left = left[moved & (new.min(1) > -0.5)]
            if len(left) == 0:
                break
        # the curve may enter and leave through the same face: there are two zeros,
        # and the iteration finds at most one. We look for all of them, and an even number counts as none
        near = np.where(lam.min(1) > -3)[0]
        if len(near):
            lam[near] = self.parity(v[near], Pi[near], lam[near])
        return lam

    def parity(self, v, Pi, lam, steps=12):
        k, n = self.k, self.n
        Pi = Pi.reshape(-1, k + 1, n, n)
        U = np.linalg.eigh(Pi.mean(1))[1][:, :, -k:]

        def G(a):  # the projection onto E(x), written in the basis of the center
            A = np.linalg.eigh(np.einsum("ev,evij->eij", a, Pi))[1][:, :, -k:]
            return np.einsum("eik,eij,ej->ek", U, A @ A.transpose(0, 2, 1), np.einsum("ev,evn->en", a, v))

        I = np.eye(k + 1)
        starts = [lam] + [np.tile(0.8 * I[i] + 0.2 / (k + 1), (len(v), 1)) for i in range(k + 1)]
        starts += [np.tile(0.5 * I[i] + 0.5 * I[j], (len(v), 1)) for i, j in combinations(range(k + 1), 2)]
        zeros, valid = [], []
        for a in starts:
            a = np.clip(a, 0, None)
            a = a / a.sum(1, keepdims=True)
            for _ in range(steps):
                g = G(a)
                J = np.stack([(G(a + 1e-6 * (I[i] - I[0])) - g) / 1e-6 for i in range(1, k + 1)], 2)
                J[np.abs(np.linalg.det(J)) < 1e-14] = np.eye(k)
                d = -np.linalg.solve(J, g[:, :, None])[:, :, 0]
                d /= np.maximum(1, np.abs(d).max(1, keepdims=True) / 0.5)
                a = a + np.c_[-d.sum(1), d]
            zeros.append(a)
            valid.append((np.abs(d).max(1) < 1e-7) & (a.min(1) >= 0))
        end, count = np.full_like(lam, -1), np.zeros(len(v), int)
        for i, (a, b) in enumerate(zip(zeros, valid)):
            for a2, b2 in zip(zeros[:i], valid[:i]):
                b = b & ~(b2 & (np.abs(a - a2).max(1) < 1e-6))
            end[b & (count == 0)] = a[b & (count == 0)]
            count += b
        end[count % 2 == 0] = -1
        return end

    def test(self, c):
        """Which simplices of dimension k contain a zero of the interpolant, and where."""
        if len(c) > 200000:
            r = [self.test(c[a:a + 200000]) for a in range(0, len(c), 200000)]
            return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
        V = self.vertices(c, self.k)
        y = self.values(V)
        ok = np.isfinite(y).all((1, 2))
        x = np.full((len(c), self.n), np.nan)
        y, V = y[ok], V[ok]
        if len(y) == 0:
            return ok, x
        if self.section:
            lam = self.section_zeros(y[:, :, :self.n], y[:, :, self.n:])
        else:
            lam = self.barycentric(y)
        x[ok] = np.where(lam.min(1, keepdims=True) >= 0, np.einsum("ev,evn->en", lam, V) * self.h + self.o, np.nan)
        return np.isfinite(x[:, 0]), x

    def start_cells(self, x):
        """Simplices with zeros in the cubes of the points x or, if there are none, in the cubes around."""
        g = np.stack(np.meshgrid(*[[0, -1, 1]] * self.n), -1).reshape(-1, self.n)
        g = g[np.argsort(np.abs(g).sum(1), kind="stable")]
        c0, t, L = np.floor((x - self.o) / self.h).astype(int), np.arange(len(self.T[self.k])), []
        for v in c0:
            for d in g:
                c = self.code(np.tile(v + d, (len(t), 1)), t, self.k)
                c = c[self.test(c)[0]]
                if len(c):
                    L.append(c)
                    break
        return np.concatenate(L)

    def traverse(self, x):
        k, m = self.k, self.n - self.k
        front = np.unique(self.start_cells(np.atleast_2d(x)))
        seen, above, found = front, np.zeros(0, np.int64), [front]
        while len(front):
            c = np.unique(self.neighbors(front, k, True)[1])
            c = c[~np.isin(c, above)]
            above = np.r_[above, c]
            t = np.unique(self.neighbors(c, k + 1, False)[1])
            t = t[~np.isin(t, seen)]
            seen = np.r_[seen, t]
            front = t[self.test(t)[0]] if len(t) else t
            found.append(front)
        S = np.unique(np.concatenate(found))
        self.tested = len(seen)
        P, cell, num = self.test(S)[1], [], [len(S)]
        for l in range(k, k + m):
            c = np.unique(self.neighbors(S, l, True)[1])
            good = np.isfinite(self.values(self.vertices(c, l + 1))).all((1, 2))
            c = c[good]
            i, f = self.neighbors(c, l + 1, False)
            p = np.searchsorted(S, f)
            b = S[np.minimum(p, len(S) - 1)] == f
            cell.append(np.c_[i[b], p[b]])
            S = c
            num.append(len(S))
        return dict(P=P, cells=[None] + cell, num=num)


def euler(C):
    return sum((-1)**j * a for j, a in enumerate(C["num"]))


def boundary(C):
    """Number of edges with a number of endpoints different from 2, and of cells of
    dimension m-1 that are not in exactly two of dimension m."""
    m = len(C["num"]) - 1
    a = np.bincount(C["cells"][1][:, 0], minlength=C["num"][1])
    b = np.bincount(C["cells"][m][:, 1], minlength=C["num"][m - 1])
    return int(np.sum(a != 2)), int(np.sum(b != 2))


def edges(C):
    """The two vertices of each edge."""
    e = C["cells"][1]
    o = e[np.argsort(e[:, 0], kind="stable")]
    a = np.bincount(o[:, 0], minlength=C["num"][1])
    r = o[a[o[:, 0]] == 2]
    A = np.full((C["num"][1], 2), -1)
    A[r[::2, 0], 0], A[r[::2, 0], 1] = r[::2, 1], r[1::2, 1]
    return A


def triangles(C):
    """Splits each polygon (m = 2) into triangles with the center: (q, 3, n), and the polygon of each one."""
    A, f = edges(C), C["cells"][2]
    f = f[A[f[:, 1], 0] >= 0]
    X = C["P"][A[f[:, 1]]]
    n = np.bincount(f[:, 0], minlength=C["num"][2])
    G = np.stack([np.bincount(f[:, 0], X[:, :, j].mean(1), C["num"][2]) for j in range(X.shape[2])], 1) / np.maximum(n, 1)[:, None]
    return np.concatenate([X, G[f[:, 0]][:, None]], 1), f[:, 0]


def area(T):
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    return np.sqrt(np.maximum(np.sum(a * a, 1) * np.sum(b * b, 1) - np.sum(a * b, 1)**2, 0)) / 2


def in_triangle(x, T):
    """Point of each triangle of R^n closest to x (row by row): barycentric coordinates."""
    a, b, c = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], x - T[:, 0]
    aa, bb, ab, ac, bc = [np.sum(p * q, 1) for p, q in ((a, a), (b, b), (a, b), (a, c), (b, c))]
    D = np.maximum(aa * bb - ab**2, 1e-300)
    s, t = (bb * ac - ab * bc) / D, (aa * bc - ab * ac) / D
    L = np.stack([1 - s - t, s, t], 1)
    best = np.where((L.min(1) >= 0), 0.0, np.inf)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = T[:, j] - T[:, i]
        u = np.clip(np.sum((x - T[:, i]) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-300), 0, 1)
        r = np.sum((x - T[:, i] - u[:, None] * d)**2, 1)
        k = r < best
        best[k] = r[k]
        L[k] = 0
        L[k, i], L[k, j] = 1 - u[k], u[k]
    return L


def project(x, T, K=24):
    """Projects the points x onto the surface: point, triangle and barycentric coordinates."""
    i = cKDTree(T.mean(1)).query(x, min(K, len(T)))[1]
    q, K = i.shape
    L = in_triangle(np.repeat(x, K, 0), T[i.ravel()])
    y = np.einsum("ev,evn->en", L, T[i.ravel()]).reshape(q, K, -1)
    j = np.argmin(np.sum((y - x[:, None])**2, 2), 1)
    r = np.arange(q)
    return y[r, j], i[r, j], L.reshape(q, K, 3)[r, j]


def trim(C, good):
    """Part of the complex whose vertices satisfy good."""
    P, num, cell, g = C["P"][good], [int(good.sum())], [None], np.asarray(good)
    for j in range(1, len(C["num"])):
        c = C["cells"][j]
        ok = np.ones(C["num"][j], bool)
        ok[c[~g[c[:, 1]], 0]] = False
        new, old = np.cumsum(ok) - 1, np.cumsum(g) - 1
        c = c[ok[c[:, 0]]]
        cell.append(np.c_[new[c[:, 0]], old[c[:, 1]]])
        num.append(int(ok.sum()))
        g = ok
    return dict(P=P, cells=cell, num=num)


def boundary_curves(C):
    """How many closed curves form the boundary of a complex with m = 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = edges(C)[np.bincount(C["cells"][2][:, 1], minlength=C["num"][1]) == 1]
    if len(A) == 0:
        return 0
    v, i = np.unique(A, return_inverse=True)
    i = i.reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(A)), i.T), shape=(len(v),) * 2), directed=False)[0]


def components(C):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = edges(C)
    A = A[A[:, 0] >= 0]
    return connected_components(coo_matrix((np.ones(len(A)), A.T), shape=(len(C["P"]),) * 2), directed=False)[0]
