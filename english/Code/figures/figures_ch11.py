"""Generates the figures and the numbers of the tables of Chapter 11.

Parts, on the command line: cost, pca, batches, network (three minutes, almost all of them in the mesh of R^6), free, auto, s2s2, fch, exercises.
Uses NumPy, SciPy, Matplotlib and, in the part s2s2, Numba. The times depend on the computer."""
from math import gamma
from pathlib import Path
from time import time
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
import codimension as cd
from align import align
from correct import correct
from mesh import Mesh, euler, boundary, components, triangles
from parallel import build_batch, align_levels, F_blocks
from network import create, train, evaluate_network

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
parts = sys.argv[1:] or ["cost", "pca", "batches", "network", "free", "auto", "s2s2", "fch", "exercises"]
two_pi = 2 * np.pi
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
supports = lambda n: np.pi**(n / 2) / gamma(n / 2 + 1) * (0.75 * np.sqrt(n))**n


def save(name):
    plt.savefig(root / "Figures" / f"{name}.pdf")
    plt.close()


def sphere(g, q):
    v = g.normal(size=(q, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def synchronize(P):
    E, _ = cd.overlapping(P)
    P = cd.rotate(P, cd.synchronize(P, E)[0])
    c = cd.agreement(P, cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray"))
    return P, c


if "cost" in parts:
    g, med = np.random.default_rng(0), []
    Y = sphere(g, 20000)
    for n in range(3, 9):
        Q = np.linalg.qr(g.normal(size=(n, n)))[0]
        X = Y @ Q[:, :3].T + 0.01 * g.normal(size=(20000, n))
        P = cd.build(X, 2, 0.2)
        i = cd.pairs(P, X[:4000])[0]
        t = time(); cd.section(P, X[:4000]); t = time() - t
        med.append(len(i) / 4000)
        print(n, "3^n", 3**n, "mean over the full box %.1f" % supports(n), "supports", len(P["c"]), "per point %.1f" % med[-1], "%.0f us per value" % (t / 4e-3), flush=True)
        if n <= 6:
            P, _ = synchronize(P)
            z = cd.to_zeros(P, X[:10])[0][:3]
            M = Mesh(lambda x: cd.F(P, x), n, n - 2, 0.1)
            t = time(); C = M.traverse(z)
            print("   mesh", C["num"], "chi", euler(C), boundary(C), "tested", M.tested, "values of F", len(M.vk), "%.1f s" % (time() - t), flush=True)
    n = np.arange(3, 9)
    plt.figure(figsize=(3.9, 2.7))
    plt.semilogy(n, 3.0**n, "-", c="0.6", label="$3^n$")
    plt.semilogy(n, [supports(a) for a in n], "s--", c=colors[1], ms=4, label="full box of supports")
    plt.semilogy(n, med, "o-", c=colors[0], ms=4, label="sphere $S^2$ in $\\mathbb{R}^n$")
    plt.xlabel("$n$"); plt.ylabel("supports per point"); plt.legend()
    save("ch11_cost")

if "pca" in parts:
    g, D = np.random.default_rng(1), 30
    amp = [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]
    curve = lambda t: np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in amp]).T
    Q = np.linalg.qr(g.normal(size=(D, D)))[0][:, :10]
    q, s = 3000, 0.03
    t = g.uniform(0, two_pi, q)
    X = curve(t) @ Q.T + s * g.normal(size=(q, D))
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    print("variances", np.round(S[:12]**2 / q, 4), "total", round(np.sum(S**2) / q, 3))
    tt = np.linspace(0, two_pi, 1200, endpoint=False)
    G = curve(tt) @ Q.T
    dd = np.linalg.norm(G[:, None] - G[None], axis=2) + np.eye(1200)
    am = X[:1500]; da = np.linalg.norm(am[:, None] - am[None], axis=2); far = da > 0.5
    store = {}
    for d in range(2, 8):
        W = Vt[:d].T
        Z, z = (X - mu) @ W, (G - mu) @ W
        c = (np.linalg.norm(z[:, None] - z[None], axis=2) / dd + np.eye(1200)).min()
        ca = (np.linalg.norm(Z[:1500, None] - Z[None, :1500], axis=2)[far] / da[far]).min()
        t0 = time()
        P = cd.build(Z, 1, 0.15)
        P = cd.rotate(P, align(P["N"], cd.overlapping(P)[1]))
        y, r = cd.to_zeros(P, Z[:20])
        C = Mesh(lambda x: cd.F(P, x), d, d - 1, 0.075 if d < 6 else 0.15).traverse(y[r < 1e-6][:3])
        t0 = time() - t0
        p = C["P"]
        # lost coordinates: mean, with a line, of the 60 nearest data in R^d
        L = p @ W.T + mu
        i = cKDTree(Z).query(p, 60)[1]
        for a in range(len(p)):
            B = Z[i[a]] - Z[i[a]].mean(0)
            u = np.linalg.svd(B, full_matrices=False)[2][0]
            A = np.c_[np.ones(60), (Z[i[a]] - p[a]) @ u]
            R = X[i[a]] - mu - Z[i[a]] @ W.T
            L[a] += np.linalg.lstsq(A, R, rcond=None)[0][0]
        e = lambda y: cKDTree(G).query(y)[0]
        store[d] = Z, p
        print(d, "residual %.3f" % np.sqrt(np.sum(S[d:]**2) / q), "c %.3f" % c, "in the sample %.3f" % ca, "supports", len(P["c"]), C["num"], boundary(C), components(C),
              "noise %.3f" % rms(cKDTree(z).query(Z)[0]), "error %.3f" % rms(e(p @ W.T + mu)), "restored %.3f" % rms(e(L)), "%.1f s" % t0, flush=True)
    f, ax = plt.subplots(1, 3, figsize=(6.2, 2.1))
    for a, (i, j, title) in zip(ax, ((0, 1, "(a) coordinates 1 and 2"), (2, 3, "(b) coordinates 3 and 4"), (0, 2, "(c) coordinates 1 and 3"))):
        Z, _ = store[4]
        a.scatter(Z[:, i], Z[:, j], c=t, cmap="twilight", s=1.5, lw=0, rasterized=True)
        a.set_aspect("equal"); a.set_title(title, fontsize=9); a.set_xticks([]); a.set_yticks([])
    save("ch11_curve")

s2 = lambda g, q: (lambda a, b: np.c_[(1 + 0.45 * b[:, :1]) * a, 0.45 * b[:, 1:]])(sphere(g, q), (lambda b: b[g.uniform(size=4 * q) < ((1 + 0.45 * b[:, 0]) / 1.45)**2][:q])(sphere(g, 4 * q)))

if "batches" in parts:
    g = np.random.default_rng(32)
    Z = s2(g, 60000) + 0.01 * g.normal(size=(60000, 5))
    t = time(); P = cd.build(Z, 4, 0.2); t1 = time() - t
    print("one by one: supports", len(P["c"]), "%.2f s" % t1)
    for p in (1, 2, 4):
        t = time(); L = build_batch(Z, 4, 0.2, p, minimum=1); t2 = time() - t
        print("in blocks, processes", p, "%.2f s" % t2, flush=True)
    t = time(); L, levels, _ = align_levels(L); print("alignment by levels", levels, "%.2f s" % (time() - t))
    for p in (1, 2, 4):
        t = time(); F_blocks(L, Z, p); print("60000 values of F, processes", p, "%.2f s" % (time() - t), flush=True)

if "network" in parts:
    g, q = np.random.default_rng(7), 40000
    emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]
    X = emb(*g.uniform(0, two_pi, (2, q))) + 0.01 * g.normal(size=(q, 6))
    a = np.linspace(0, two_pi, 500, endpoint=False)
    G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    P = build_batch(X, 2, 0.2)
    c = cd.agreement(align_levels(P)[0], cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray"))
    print("supports", len(P["c"]), "aligned by levels: opposite pairs %.4f" % np.mean(c < 0))
    P, c = synchronize(P)
    print("synchronized: opposite pairs", np.mean(c < 0), "smallest agreement %.3f" % c.min())
    f = lambda x: cd.F(P, x)
    # training sample: points around the data, up to distance 0.33
    x = g.normal(size=(160000, 6))
    x *= (0.33 * np.sqrt(g.uniform(size=160000)) / np.linalg.norm(x, axis=1))[:, None]
    x += X[g.integers(q, size=160000)]
    y = F_blocks(P, x, 4); ok = np.isfinite(y[:, 0])
    r = create([6, 96, 96, 4])
    t = time(); e = train(r, x[ok], y[ok], 10000); print("training %.0f s" % (time() - t), "error %.4f" % e, "numbers in the network", sum(w.size + b.size for w, b in r))
    on = emb(*g.uniform(0, two_pi, (2, 20000)))
    n = lambda y: rms(np.linalg.norm(y, axis=1))
    print("|F| on M %.4f" % n(f(on)), "network %.4f" % n(evaluate_network(r, on)))
    t = time(); f(on); a = time() - t; t = time(); [evaluate_network(r, on) for _ in range(5)]; b = (time() - t) / 5
    print("time per value, in us: F %.0f, network %.1f" % (a / 2e4 * 1e6, b / 2e4 * 1e6), flush=True)
    kdtree = cKDTree(X)

    def network(x):
        y = evaluate_network(r, x).astype(float)
        y[kdtree.query(x, distance_upper_bound=0.33)[0] > 0.33] = np.nan
        return y

    z, s = cd.to_zeros(P, X[:50])
    for name, h, x0 in (("direct", f, z[s < 1e-6][:3]), ("network", network, correct(lambda x: evaluate_network(r, x, True), X[:3], 5))):
        M = Mesh(h, 6, 4, 0.12)
        t = time(); C = M.traverse(x0)
        print(name, C["num"], "chi", euler(C), boundary(C), "distance %.4f" % rms(G.query(C["P"])[0]), "|F| %.4f" % n(f(C["P"][:20000])), "values", len(M.vk), "%.0f s" % (time() - t), flush=True)
    p = C["P"][g.permutation(len(C["P"]))[:20000]]
    for j in range(1, 4):
        p = correct(lambda x: cd.F(P, x, True), p, 1)
        print("correction", j, "distance %.4f" % rms(G.query(p)[0]), "|F| %.1e" % n(f(p)), flush=True)

if "free" in parts:
    # the network with no distance limit, trained with F aligned only by levels (with contradictions)
    g, q = np.random.default_rng(7), 40000
    emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]
    X = emb(*g.uniform(0, two_pi, (2, q))) + 0.01 * g.normal(size=(q, 6))
    a = np.linspace(0, two_pi, 500, endpoint=False)
    G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    P = build_batch(X, 2, 0.2)
    for name, P1 in (("synchronized", synchronize(P)[0]), ("by levels", align_levels(P)[0])):
        g = np.random.default_rng(8)
        x = g.normal(size=(160000, 6))
        x *= (0.33 * np.sqrt(g.uniform(size=160000)) / np.linalg.norm(x, axis=1))[:, None]
        x += X[g.integers(q, size=160000)]
        y = F_blocks(P1, x, 4); ok = np.isfinite(y[:, 0])
        r = create([6, 96, 96, 4]); train(r, x[ok], y[ok], 10000)
        x0 = correct(lambda x: evaluate_network(r, x, True), X[:50], 5)
        C = Mesh(lambda x: evaluate_network(r, x).astype(float), 6, 4, 0.2).traverse(x0[:3])
        d = G.query(C["P"])[0]
        print("no limit,", name, C["num"], "distance %.4f" % rms(d), "maximum %.2f" % d.max(), flush=True)

if "auto" in parts:
    g = np.random.default_rng(0)
    t = np.sort(g.uniform(0, two_pi, 1000))
    X = np.c_[np.cos(t), np.sin(t)] + 0.01 * g.normal(size=(1000, 2))
    a = np.linspace(0, two_pi, 2000, endpoint=False)
    Y = np.c_[np.cos(a), np.sin(a)]
    f, ax = plt.subplots(1, 3, figsize=(6.2, 2.1))
    for d in (1, 2):
        for s in range(5):
            r = create([2, 32, 32, d, 32, 32, 2], s)
            train(r, X, X, 6000, 256)
            z = evaluate_network(r, Y); e = np.linalg.norm(z - Y, axis=1)
            print("code of dimension", d, "seed", s, "error %.4f" % rms(e), "maximum %.3f" % e.max(), "fraction with error > 0.1: %.3f" % np.mean(e > 0.1), flush=True)
            if s == 0:
                ax[d - 1].plot(*Y.T, c="0.8", lw=4); ax[d - 1].plot(*np.r_[z, z[:1]].T, c=colors[d - 1], lw=1)
                ax[d - 1].set_aspect("equal"); ax[d - 1].set_title("(%s) code in $\\mathbb{R}%s$" % ("ab"[d - 1], "" if d == 1 else "^2"), fontsize=9)
                ax[d - 1].set_xticks([]); ax[d - 1].set_yticks([])
                if d == 1:
                    ax[2].plot(a, evaluate_network(r[:3], Y)[:, 0], c=colors[0], lw=1)
                    ax[2].set_title("(c) the code of (a)", fontsize=9); ax[2].set_xlabel("angle"); ax[2].set_xticks([0, np.pi, two_pi], ["$0$", "$\\pi$", "$2\\pi$"])
    plt.tight_layout()
    save("ch11_autoencoder")

if "s2s2" in parts:
    from cubes import vertices_near, count_kuhn, dual_surface, table, betti_cubes
    g, q, h = np.random.default_rng(32), 150000, 0.13
    Q, b = np.linalg.qr(g.normal(size=(32, 32)))[0], g.normal(size=32)
    X = s2(g, q) @ Q[:, :5].T + b + 0.01 * g.normal(size=(q, 32))

    def dist(y):
        x = (y - b) @ Q
        d = np.sqrt((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + np.sum(x[:, 3:5]**2, 1)) - 0.45
        return np.hypot(d, np.linalg.norm(x[:, 5:], axis=1))

    t = time(); mu = X.mean(0); w, V = np.linalg.eigh(np.cov(X.T)); w, V = w[::-1], V[:, ::-1]
    print("variances", np.round(w[:7], 5), "%.2f s" % (time() - t))
    Z = (X - mu) @ V[:, :5]; back = lambda z: z @ V[:, :5].T + mu
    print("distance of the data: in R^32 %.4f, in 5 coordinates %.4f" % (rms(dist(X)), rms(dist(back(Z)))))
    k = cKDTree(Z).query_ball_point(Z[:2000], 0.218)
    e = np.array([np.linalg.eigvalsh(np.cov(Z[i].T))[::-1] for i in k]); print("local eigenvalues / the first", np.round(np.median(e / e[:, :1], axis=0), 3))
    o = h * 0.3819 * np.sqrt(np.arange(2, 7))
    for minimum in (10, 30):
        t = time(); P = build_batch(Z, 4, h, 4, minimum=minimum); P, levels, _ = align_levels(P)
        print("minimum", minimum, "supports", len(P["c"]), "levels", levels, "%.1f s" % (time() - t), flush=True)
        t = time(); v = vertices_near(Z, h, o); y = F_blocks(P, v * h + o, 4, extend=True)[:, 0]
        print("   vertices", len(v), "%.1f s" % (time() - t), flush=True)
        s = np.sign(y).astype(np.int8)
        t = time(); num, outside = count_kuhn(v, s); print("   Kuhn", num, "chi", sum((-1)**j * a for j, a in enumerate(num)), "incomplete", outside, "%.1f s" % (time() - t), flush=True)
        t = time(); D = dual_surface(v, s); r = betti_cubes(D); print("   dual", len(D), "Betti", r[0], "cells", r[1], "%.1f s" % (time() - t))
        T, lo = table(v, s); I = -np.ones(T.shape, int); I[tuple((v - lo).T)] = np.arange(len(v)); p = []
        for a in range(5):
            i = D[D[:, a] % 2 == 0]; j = i.copy(); j[:, a] += 1; i = i.copy(); i[:, a] -= 1
            A, B = I[tuple((i.T - 1) // 2)], I[tuple((j.T - 1) // 2)]
            x = v[A] * h + o; x[:, a] += y[A] / (y[A] - y[B]) * h; p.append(x)
        e = dist(back(np.concatenate(p))); print("   distance of the zeros on the edges: %.4f, maximum %.4f" % (rms(e), e.max()), flush=True)
    f = plt.figure(figsize=(6.4, 2.3))
    ax = f.add_subplot(1, 3, 1)
    ax.semilogy(np.arange(1, 33), w, "o", ms=3, c=colors[0]); ax.set_xlabel("component"); ax.set_ylabel("variance"); ax.set_title("(a) PCA in $\\mathbb{R}^{32}$", fontsize=9)
    c0 = (b - mu) @ V[:, :5]
    for j, (axes, title) in enumerate((((0, 1, 3), "(b) $z_3=z_5=0$"), ((0, 1, 2), "(c) $z_4=z_5=0$"))):
        def cut(x):
            z = np.tile(c0, (len(x), 1)); z[:, axes] += x
            return cd.F(P, z)
        x = np.array([[1.45, 0, 0], [0.55, 0, 0]]) if j else np.array([[1.45, 0, 0]])
        C = Mesh(cut, 3, 1, 0.1).traverse(x)
        print("cut", C["num"], euler(C), boundary(C), components(C))
        T, _ = triangles(C); m = T.mean(1)
        T = T[(m[:, 1] > 0) | (m[:, 2] < 0)] if j else T
        nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-30
        light = 0.45 + 0.55 * np.abs(nn @ np.array([0.3, -0.6, 0.74]))
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        base = np.array(matplotlib.colors.to_rgb(colors[j])); r = np.linalg.norm(T.mean(1), axis=1)
        color = np.where((j == 1) & (r < 1), 1, 0)[:, None] * np.array(matplotlib.colors.to_rgb(colors[2])) + np.where((j == 1) & (r < 1), 0, 1)[:, None] * base
        ax = f.add_subplot(1, 3, j + 2, projection="3d")
        ax.add_collection3d(Poly3DCollection(T, facecolors=np.clip(color * light[:, None] + 0.15, 0, 1), edgecolors="none", rasterized=True))
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1); ax.set_box_aspect((1, 1, 1)); ax.view_init(35, -60); ax.set_axis_off(); ax.set_title(title, fontsize=9)
    save("ch11_s2s2")

if "fch" in parts:
    # faces of dimension k = n - 2 crossed by the sphere S^2, in any position: direct count, exact mean and bound
    from itertools import combinations
    g, h = np.random.default_rng(3), 0.1
    for n in (3, 4, 5, 6, 8, 12, 20):
        count, mean = [], []
        for _ in range(20):
            Q, o = np.linalg.qr(g.normal(size=(n, n)))[0][:, :3], g.uniform(size=n) * h
            u = sphere(g, 4000)
            b = np.linalg.svd(u[:, None], full_matrices=True)[2][:, 1:]        # tangent basis at each point
            T = np.einsum("na,eta->ent", Q, b)
            add_up, total = 0, 0
            for i, j in combinations(range(n), 2):
                add_up += np.abs(T[:, i, 0] * T[:, j, 1] - T[:, i, 1] * T[:, j, 0]).mean()
                # x_i = a, x_j = b on the mesh: two solutions on the sphere if the distance from the line to the origin is less than 1
                A = Q[[i, j]]; G = np.linalg.inv(A @ A.T)
                r = np.arange(-12, 13) * h
                p = np.stack(np.meshgrid(r + o[i], r + o[j]), -1).reshape(-1, 2)
                total += 2 * np.sum(np.einsum("ea,ab,eb->e", p, G, p) < 1)
            count.append(total); mean.append(add_up * 4 * np.pi / h**2)
        # simplices traversed in a cube of dimension k + 1, with affine F: changes of order of the coordinates between entry and exit
        k, L = n - 2, []
        for _ in range(4000):
            x, d = g.uniform(size=k + 1), g.normal(size=k + 1)
            t = np.sort([-x / d, (1 - x) / d], axis=0); a, b = x + t[0].max() * d, x + t[1].min() * d
            i, j = np.triu_indices(k + 1, 1)
            L.append(1 + np.sum((a[i] - a[j]) * (b[i] - b[j]) < 0))
        print("n", n, "faces %.0f" % np.mean(count), "exact mean %.0f" % np.mean(mean), "bound %.0f" % (np.sqrt(n * (n - 1) / 2) * 4 * np.pi / h**2),
              "| simplices per cube: mean %.1f, largest %d, bound %d, (k+1)! = %.0f" % (np.mean(L), max(L), 1 + k * (k + 1) // 2, gamma(k + 2)), flush=True)

if "exercises" in parts:
    for n in (3, 5, 10, 20):
        x = 0.75 * np.sqrt(two_pi * np.e); print(n, "exact %.4g" % supports(n), "asymptotic %.4g" % (x**n / np.sqrt(np.pi * n)))
    # random projection of the curve of the part pca
    g = np.random.default_rng(5); t = np.linspace(0, two_pi, 600, endpoint=False)
    Y = np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]]).T @ np.linalg.qr(g.normal(size=(30, 30)))[0][:, :10].T
    dd = np.linalg.norm(Y[:, None] - Y[None], axis=2) + np.eye(600)
    for d in (3, 4, 6, 10, 20):
        c = []
        for _ in range(40):
            z = Y @ np.linalg.qr(g.normal(size=(30, d)))[0] * np.sqrt(30 / d)
            c.append((np.linalg.norm(z[:, None] - z[None], axis=2) / dd + np.eye(600)).min())
        print("random, d", d, "median c %.2f, from %.2f to %.2f" % (np.median(c), min(c), max(c)))
