"""Generates the figures and the numbers of the tables of Chapter 9.

Parts, on the command line: cycles, meshes, pentagon, orientation, rips, diagrams, laplacian, exercises.
The parts diagrams and exercises use the package ripser; the others, only NumPy, SciPy and Matplotlib."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from align import align
from codimension import build, overlapping, rotate, F, to_zeros, section
from homology import reduce, betti, rips
from mesh import Mesh, euler, boundary, triangles, trim
from topology import faces, spread, close_up, betti_real, square, persistent_laplacian

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
parts = sys.argv[1:] or ["cycles", "meshes", "pentagon", "orientation", "rips", "diagrams", "laplacian", "exercises"]
two_pi = 2 * np.pi


def roll(q=12000, sg=0.008, s=3):
    r = np.random.default_rng(s); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q)
    return np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + sg * r.normal(size=(q, 3))


def torus(q, r):
    t = r.uniform(0, two_pi, (q, 2))
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])]


def klein(q, r):
    u, w = r.uniform(0, two_pi, (2, q))
    return np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)


def circle(q=80, sg=0.05):
    r = np.random.default_rng(1); a = r.uniform(0, two_pi, q)
    return np.c_[np.cos(a), np.sin(a)] + sg * r.normal(size=(q, 2))


def links(x):
    a, b, c = x[:, :2], x[:, 2:4], x[:, 4:]; n = lambda z: np.sum(z * z, 1) - 1
    return np.stack([n(a - [1, 0]), n(b - a), n(c - b), n(c)], 1)


def pentagon(a, b, s):
    """Configuration with bars 2 and 3 at the angles a and b."""
    p2 = np.array([1 + np.cos(a), np.sin(a)]); p3 = p2 + [np.cos(b), np.sin(b)]; r = np.hypot(*p3)
    return np.r_[p2, p3, p3 / 2 + s * np.sqrt(1 - r**2 / 4) * np.array([-p3[1], p3[0]]) / r]


def link_distance(X):
    Y = X.copy()
    for _ in range(15):
        a, b, c = Y[:, :2], Y[:, 2:4], Y[:, 4:]; J = np.zeros((len(Y), 4, 6)); J[:, 0, :2] = a - [1, 0]; J[:, 1, :2] = a - b; J[:, 1, 2:4] = b - a; J[:, 2, 2:4] = b - c; J[:, 2, 4:] = c - b; J[:, 3, 4:] = c; J *= 2
        Y -= np.einsum("eji,ej->ei", J, np.linalg.solve(J @ J.transpose(0, 2, 1), links(Y)[:, :, None])[:, :, 0])
    return np.linalg.norm(X - Y, axis=1)


def surface(ax, T, color, view):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; c = np.array(matplotlib.colors.to_rgb(color)) * (0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.35, 0.82])))[:, None]
    ax.add_collection3d(Poly3DCollection(T, facecolors=np.c_[c, np.full(len(c), 0.55)], linewidths=0, rasterized=True)); q = T.reshape(-1, 3); b, e = q.min(0), q.max(0); ax.set(xlim=(b[0], e[0]), ylim=(b[1], e[1]), zlim=(b[2], e[2])); ax.set_box_aspect(e - b, zoom=1.3); ax.view_init(*view); ax.set_axis_off()


if "cycles" in parts:
    # a triangulated annulus: two loops around the hole and one that is a boundary
    N = 12; P = np.array([[(1 + 0.6 * j) * np.cos(two_pi * (i + j / 2) / N), (1 + 0.6 * j) * np.sin(two_pi * (i + j / 2) / N)] for j in range(3) for i in range(N)]); v = lambda i, j: j * N + i % N
    T = [t for j in range(2) for i in range(N) for t in ((v(i, j), v(i + 1, j), v(i, j + 1)), (v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)))]; S = close_up(T); n = {s: a for a, s in enumerate(sum(S, []))}
    print("annulus: %s, Betti %s, real %s" % ([len(s) for s in S], betti([[n[s[:i] + s[i + 1:]] for i in range(len(s))] if len(s) > 1 else [] for s in n], [len(s) - 1 for s in n]), betti_real(S)))
    fig, a = plt.subplots(figsize=(2.5, 2.5)); a.triplot(*P.T, T, c="0.75", lw=0.5)
    region = [T[2 * 0], T[1], T[2 * N], T[2 * N + 1], T[2]]; count = {}
    for t in region:
        a.fill(*P[list(t)].T, color="#dbe9f4", lw=0)
        for e in ((0, 1), (0, 2), (1, 2)):
            k = tuple(sorted((t[e[0]], t[e[1]]))); count[k] = count.get(k, 0) + 1
    for k, c in count.items():
        if c == 1:
            a.plot(*P[list(k)].T, c=colors[0], lw=2)
    a.plot(*P[[v(i, 0) for i in range(N + 1)]].T, c=colors[1], lw=2)
    outside = [v(i, 2) for i in range(3, 9)] + [v(i, 1) for i in range(9, N + 4)] + [v(3, 2)]
    a.plot(*P[outside].T, c=colors[2], lw=2, ls="--"); print("edges of the outer loop:", all(tuple(sorted(e)) in n for e in zip(outside, outside[1:])))
    a.set_aspect("equal"); a.axis("off"); fig.savefig(root / "Figures/cycles.pdf"); plt.close()

if "meshes" in parts:
    def count(name, C):
        t = time.time(); b = betti(*faces(C)); print("%s: %s, V-E+F...=%d, defects %s, Betti %s, %.1f s" % (name, C["num"], euler(C), boundary(C), b, time.time() - t), flush=True)
    move = lambda f, n, k, h, p: Mesh(f, n, k, h).traverse(np.array([p], float))
    count("sphere", move(lambda x: np.sum(x**2, 1, keepdims=True) - 1, 3, 1, 0.2, [1, 0, 0]))
    count("torus", move(lambda x: np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36], 1), 4, 2, 0.2, [1, 0, 0.6, 0]))
    count("two holes", move(lambda x: ((x[:, 0]**2 * (1 - x[:, 0]**2) - x[:, 1]**2)**2 + x[:, 2]**2 - 0.01)[:, None], 3, 1, 0.05, [1.05, 0, 0]))
    count("sphere x circle", move(lambda x: ((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + x[:, 3]**2 - 0.36)[:, None], 4, 1, 0.35, [1.6, 0, 0, 0]))
    X = roll(); P = build(X, 2, 0.15); P = rotate(P, align(P["N"], overlapping(P)[1])); z, s = to_zeros(P, X[:20]); C = Mesh(lambda x: F(P, x), 3, 1, 0.075).traverse(z[s < 1e-6][:3]); count("roll", trim(C, cKDTree(X).query(C["P"])[0] < 0.05))
    r = np.random.default_rng(2); u, w = r.uniform(0, two_pi, 20000), r.uniform(-0.4, 0.4, 20000); X = np.stack([(1 + w * np.cos(u / 2)) * np.cos(u), (1 + w * np.cos(u / 2)) * np.sin(u), w * np.sin(u / 2)], 1)
    P = build(X, 2, 0.2); z, s = to_zeros(P, X[:20]); C = Mesh(lambda x: section(P, x, True), 3, 1, 0.07, True).traverse(z[s < 1e-6][:3]); count("Möbius", trim(C, cKDTree(X).query(C["P"])[0] < 0.05))

if "pentagon" in parts:
    for h in (0.4, 0.3, 0.2):
        C = Mesh(links, 6, 4, h).traverse(pentagon(1.2, 2.5, 1)[None]); d = link_distance(C["P"]); print("pentagon, h=%g: %s, V-E+F=%d, defects %s, error %.4f, Betti %s" % (h, C["num"], euler(C), boundary(C), np.sqrt(np.mean(d**2)), betti(*faces(C))), flush=True)
        G = C if h == 0.4 else G
    fig = plt.figure(figsize=(4.8, 2.2)); a = fig.add_axes([0, 0.05, 0.42, 0.9])
    for i, (u, w, s) in enumerate(((1.2566, 2.5133, 1), (0.6, 2.9, 1), (2.6, 0.9, 1), (1.0, 3.6, -1), (-0.5, 1.9, 1), (2.2, 4.4, 1))):
        p = pentagon(u, w, s); q = np.r_[0, 0, 1, 0, p, 0, 0].reshape(-1, 2) + [3.0 * (i % 3), -2.6 * (i // 3)]; a.plot(*q.T, "-o", c=colors[0], ms=2.5, lw=1.1); a.plot(*q[:2].T, c="k", lw=2.2)
    a.set_aspect("equal"); a.axis("off"); b = fig.add_axes([0.42, 0, 0.58, 1], projection="3d"); m = G["P"].mean(0); V = np.linalg.svd(G["P"] - m, full_matrices=False)[2]; surface(b, (triangles(G)[0] - m) @ V[:3].T, "#7fb2d9", (28, -60)); fig.savefig(root / "Figures/pentagon.pdf"); plt.close()

if "orientation" in parts:
    for name, flip in (("torus", False), ("Klein", True)):
        S = close_up(square(8, 8, flip)); n = {s: a for a, s in enumerate(sum(S, []))}; print(name, [len(s) for s in S], "modulo 2:", betti([[n[s[:i] + s[i + 1:]] for i in range(len(s))] if len(s) > 1 else [] for s in n], [len(s) - 1 for s in n]), "real:", betti_real(S))

if "rips" in parts:
    X = circle(36, 0.06); D = cdist(X, X); fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75))
    G, e, dim = rips(D, 2.5); pair, unpaired = reduce(G); L = sorted([(e[j] - e[i], e[i], e[j]) for i, j in pair.items() if dim[i] == 1], reverse=True)[:2]; print("36 points: longest loops", np.round(L, 2).tolist(), "joins everything at %.2f" % max(e[j] for i, j in pair.items() if dim[i] == 0))
    for a, s in zip(ax, (0.3, 0.8, 1.8)):
        H, _, dim = rips(D, s); b = betti(H, dim); print("scale %g: Betti %s, cells %s" % (s, b[:2], np.bincount(dim)))
        for i in range(36):
            for j in range(i):
                if D[i, j] <= s:
                    a.plot(*X[[i, j]].T, c=colors[0], lw=0.4, alpha=0.7)
                    [a.fill(*X[[i, j, k]].T, color="#a9cbe6", lw=0, zorder=0) for k in range(j) if D[i, k] <= s and D[j, k] <= s]
        a.plot(*X.T, ".", c="k", ms=3); a.set_aspect("equal"); a.axis("off"); a.set_title("$r=%s$" % str(s), fontsize=9)
    fig.savefig(root / "Figures/rips.pdf"); plt.close()
    X = circle(); t = time.time(); G, e, dim = rips(cdist(X, X), 2.0); pair, _ = reduce(G); print("80 points: %d cells, %.1f s, longest loop" % (len(G), time.time() - t), max((e[j] - e[i], e[i], e[j]) for i, j in pair.items() if dim[i] == 1))

if "diagrams" in parts:
    from ripser import ripser
    from rotating_images import rotating_images
    def bars(name, X, j=3, **k):
        t = time.time(); D = ripser(X, **k)["dgms"]; print("%s, %.1f s" % (name, time.time() - t))
        for i, d in enumerate(D):
            print("   dimension %d:" % i, np.round(d[np.argsort(d[:, 0] - d[:, 1])][:j], 2).tolist())
        return D
    r = np.random.default_rng(1); T = torus(20000, r) + 0.02 * r.normal(size=(20000, 4)); i, e = spread(T, 350, r); print("covering %.3f" % e); A = bars("torus", T[i], maxdim=2, thresh=1.9)
    R = roll(); i, e = spread(R, 800, r); print("covering %.3f" % e); B = bars("roll", R[i], maxdim=1)
    K = klein(20000, r); i, e = spread(K, 400, r); print("covering %.3f" % e); [bars("Klein, modulo %d" % c, K[i], maxdim=2, thresh=1.0, coeff=c) for c in (2, 3)]
    X = circle(); C = bars("circle", X); bars("circle and a point at the center", np.r_[X, [[0, 0]]])
    X = rotating_images(np.sort(r.uniform(0, two_pi, 120))); D = cdist(X, X); print("images: largest distance %.1f" % D.max()); bars("120 images", D, distance_matrix=True); bars("120 images with noise 0.2", X + 0.2 * r.normal(size=X.shape))
    fig, ax = plt.subplots(1, 3, figsize=(5.0, 1.9))
    for a, D, name, M in zip(ax, (C, A, B), ("circle", "torus in $\\mathbb{R}^4$", "Swiss roll"), (2.0, 1.9, 0.9)):
        a.plot([0, M], [0, M], c="0.6", lw=0.6); a.axhline(M * 1.04, c="0.6", lw=0.6, ls="--")
        for j, d in enumerate(D):
            a.plot(d[:, 0], np.where(np.isinf(d[:, 1]), M * 1.04, d[:, 1]), "o^s"[j], ms=[2.5, 3.5, 3][j], c=colors[j], mec="none", alpha=0.8, label="dimension %d" % j, clip_on=False)
        a.set(title=name, xlabel="birth", xlim=(-0.02 * M, M), ylim=(0, M * 1.08), aspect="equal"); a.title.set_fontsize(9); a.xaxis.set_major_locator(plt.MaxNLocator(3)); a.yaxis.set_major_locator(plt.MaxNLocator(3)); a.xaxis.set_major_formatter(lambda x, _: "%g" % round(x, 2)); a.yaxis.set_major_formatter(lambda x, _: "%g" % round(x, 2))
    ax[0].set_ylabel("death"); ax[1].legend(fontsize=6.5, loc="lower right", handletextpad=0.1); fig.tight_layout(w_pad=0.8); fig.savefig(root / "Figures/diagrams.pdf"); plt.close()

if "laplacian" in parts:
    t = two_pi * np.arange(24) / 24; X = np.c_[np.cos(t), np.sin(t)] + 0.05 * np.random.default_rng(5).normal(size=(24, 2)); D = cdist(X, X)
    def ate(s):
        S = [[(i,) for i in range(24)], [(i, j) for i in range(24) for j in range(i + 1, 24) if D[i, j] <= s]]; E = set(S[1]); return S + [[(i, j, k) for i, j in S[1] for k in range(j + 1, 24) if (i, k) in E and (j, k) in E]]
    G, e, dim = rips(D, 2.5); pair, unpaired = reduce(G); inf = float("inf"); death = {i: e[pair[i]] if i in pair else inf for i in list(pair) + list(unpaired)}
    for a, b in ((0.2, 0.2), (0.2, 0.5), (0.5, 0.5), (0.5, 1.2), (0.5, 1.9)):
        Sa, Sb = ate(a), ate(b); z = []
        for j in (0, 1):
            w = np.linalg.eigvalsh(persistent_laplacian(Sa, Sb, j)); z.append((int(np.sum(w < 1e-8)), sum(1 for i in death if dim[i] == j and e[i] <= a and death[i] > b), round(w[w > 1e-8].min(), 3)))
        print("scales %g and %g: (kernel, bars, smallest positive eigenvalue) %s" % (a, b, z))

if "exercises" in parts:
    from ripser import ripser
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    # regular hexagon
    t = two_pi * np.arange(6) / 6; X = np.c_[np.cos(t), np.sin(t)]; print("hexagon:", [np.round(d, 3).tolist() for d in ripser(X, maxdim=2)["dgms"]])
    # Swiss roll with the distances in the graph of 8 neighbors
    R = roll(); X = R[spread(R, 800, np.random.default_rng(1))[0]]; d, j = cKDTree(X).query(X, 9); D = shortest_path(coo_matrix((d[:, 1:].ravel(), (np.repeat(np.arange(800), 8), j[:, 1:].ravel())), shape=(800, 800)), directed=False)
    for name, A in (("in R^3", cdist(X, X)), ("in the graph", D)):
        g = ripser(A, distance_matrix=True)["dgms"][1]; print("roll, distances %s: largest %.2f, longest loops" % (name, A.max()), np.round(g[np.argsort(g[:, 0] - g[:, 1])][:3], 2).tolist())
    # pentagon with the fixed bar of length c
    for c in (0.5, 1.5, 2.5):
        def f(x):
            y = links(x); y[:, 0] = np.sum((x[:, :2] - [c, 0])**2, 1) - 1; return y
        for b in np.linspace(0, two_pi, 200):
            p2 = np.array([c - np.cos(0.3), np.sin(0.3)]); p3 = p2 + [np.cos(b), np.sin(b)]; r = np.hypot(*p3)
            if 0.3 < r < 1.8:
                break
        p = np.r_[p2, p3, p3 / 2 + np.sqrt(1 - r**2 / 4) * np.array([-p3[1], p3[0]]) / r]; C = Mesh(f, 6, 4, 0.3).traverse(p[None]); print("fixed bar %g: %s, V-E+F=%d, defects %s, Betti %s" % (c, C["num"], euler(C), boundary(C), betti(*faces(C))), flush=True)
