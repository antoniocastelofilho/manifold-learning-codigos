"""Generates the figures and the numbers of the tables of Chapter 10.

Parts, on the command line: angles, order (with the side: order 0.1), mean, spectrum, regression, unroll, drawings, exercises.
Uses NumPy, SciPy and Matplotlib."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh, splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from align import align
from heat import distance, gradient
from codimension import build, overlapping, rotate, F, to_zeros
from cotangents import cotangents
from laplacian import laplacian
from mesh import Mesh, area, project, trim, euler
from surface import indexed, weights, mesh_edges

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
nums = [float(a) for a in sys.argv[1:] if a[0].isdigit()]
parts = [a for a in sys.argv[1:] if not a[0].isdigit()] or ["angles", "order", "mean", "spectrum", "regression", "unroll", "drawings", "exercises"]
two_pi = 2 * np.pi
back = lambda a: np.abs((a + np.pi) % two_pi - np.pi)
exacts = np.sort([k * k + (l / 0.6)**2 for k in range(-9, 10) for l in range(-9, 10)])


def eigenvalues(P, T, j):
    L, M = cotangents(P, T); w, U = eigsh(L.tocsc(), j, M=M.tocsc(), sigma=-0.01, v0=np.ones(len(P))); o = np.argsort(w)
    return w[o], U[:, o]


def exact_torus(h):
    return indexed(Mesh(lambda x: np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36], 1), 4, 2, h).traverse(np.array([[1.0, 0, 0.6, 0]])))


def reconstruct(X, h, n, k, cut=None, mesh=None):
    P = build(X, n - k, h); P = rotate(P, align(P["N"], overlapping(P)[1])); z, s = to_zeros(P, X[:20]); C = Mesh(lambda x: F(P, x), n, k, mesh or h / 2).traverse(z[s < 1e-6][:3])
    if cut:
        C = trim(C, cKDTree(X).query(C["P"])[0] < cut)
    return indexed(C), C


def torus_data(q=20000, sg=0.01, s=1):
    """Data with density proportional to 1 + 0.8 cos u."""
    r = np.random.default_rng(s); u = r.uniform(0, two_pi, 3 * q); u = u[r.uniform(0, 1.8, 3 * q) < 1 + 0.8 * np.cos(u)][:q]; v = r.uniform(0, two_pi, q)
    return np.c_[np.cos(u), np.sin(u), 0.6 * np.cos(v), 0.6 * np.sin(v)] + sg * r.normal(size=(q, 4))


def roll(q=12000, sg=0.008, s=3):
    r = np.random.default_rng(s); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q)
    return np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + sg * r.normal(size=(q, 3))


def sheet(x):
    """Coordinates (length, width) of the points of the roll, on the open sheet."""
    t = np.linspace(1.4 * np.pi, 4.6 * np.pi, 40000); i = cKDTree(np.c_[t * np.cos(t), t * np.sin(t)] / 15).query(x[:, [0, 2]])[1]; t = t[i]
    s = lambda t: (t * np.sqrt(1 + t * t) + np.arcsinh(t)) / 30
    return np.c_[s(t) - s(1.5 * np.pi), x[:, 1]]


if "angles" in parts:
    P = np.array([[0, 0], [2.0, 0.25], [0.8, 1.25], [1.25, -1.05]]); fig, a = plt.subplots(figsize=(2.6, 2.2))
    a.fill(*P[[0, 1, 2]].T, color="#dbe9f4", lw=0); a.fill(*P[[0, 1, 3]].T, color="#eef4fa", lw=0)
    for i, j in ((0, 2), (1, 2), (0, 3), (1, 3)):
        a.plot(*P[[i, j]].T, c="0.4", lw=0.9)
    a.plot(*P[:2].T, c=colors[1], lw=2)
    for o, name in ((2, r"$\alpha_{ij}$"), (3, r"$\beta_{ij}$")):
        t = np.sort([np.arctan2(*(P[e] - P[o])[::-1]) for e in (0, 1)]); w = np.linspace(*t, 40); a.plot(P[o, 0] + 0.22 * np.cos(w), P[o, 1] + 0.22 * np.sin(w), c="k", lw=0.8); a.text(P[o, 0] + 0.42 * np.cos(t.mean()), P[o, 1] + 0.42 * np.sin(t.mean()), name, ha="center", va="center")
    a.text(-0.1, 0, "$i$", ha="center", va="center"); a.text(2.1, 0.27, "$j$", ha="center", va="center"); a.set_aspect("equal"); a.axis("off"); fig.savefig(root / "Figures/cotangents.pdf"); plt.close()

if "order" in parts:
    for h in nums or (0.4, 0.2, 0.1, 0.05):
        P, T = exact_torus(h); w, U = eigenvalues(P, T, 12); u, v = np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 3], P[:, 2]); r = []; W = mesh_edges(P, T)
        for i in (0, len(P) // 3, len(P) // 2):
            d = np.hypot(back(u - u[i]), 0.6 * back(v - v[i])); e = distance(P, T, i); g = dijkstra(W, directed=False, indices=i); r.append((np.mean(np.abs(e - d)) / d.mean(), np.mean(np.abs(g - d)) / d.mean()))
        print("h=%g: %d vertices, %d triangles; eigenvalues %s, exact %s; largest relative error %.5f; distances, mean relative error: heat %.4f, edges %.4f; area %.3f" % (h, len(P), len(T), np.round(w, 3), np.round(exacts[:12], 3), np.abs(w[1:] / exacts[1:12] - 1).max(), *np.mean(r, 0), area(P[T]).sum()), flush=True)

if "mean" in parts or "spectrum" in parts:
    X = torus_data(); (P, T), C = reconstruct(X, 0.2, 4, 2); L, M = cotangents(P, T); a = M.diagonal(); print("torus with variable density: V-E+F=%d, %d triangles, area %.3f of %.3f" % (euler(C), len(T), a.sum(), 2.4 * np.pi**2))
if "mean" in parts:
    y, B = weights(X, P, T, project); r = np.random.default_rng(7)
    from scipy.special import iv
    for name, f, ex in (("x1", lambda x: x[:, 0], 0.0), ("x1^2", lambda x: x[:, 0]**2, 0.5), ("exp(x1)", lambda x: np.exp(x[:, 0]), iv(0, 1))):
        m = f(X) + 0.1 * r.normal(size=len(X)); g = splu((B.T @ B + 1.0 * L).tocsc()).solve(B.T @ m); print("mean of %s: exact %.4f, of the data %.4f, over the cells %.4f, only with the measurements at the data %.4f" % (name, ex, m.mean(), a @ f(P) / a.sum(), a @ g / a.sum()))

if "spectrum" in parts:
    w, U = eigenvalues(P, T, 12); print("exact   ", np.round(exacts[:12], 3)); print("cells   ", np.round(w, 3)); Y = X[:3000]; D = cdist(Y, Y)
    for e in (0.1, 0.15, 0.2):
        for alpha in (0, 1):
            lam = laplacian(np.exp(-D**2 / (2 * e**2)), 11, alpha)[1]; g = 2 * (1 - lam) / e**2; print("graph, 3000 points, width %g, alpha=%d:" % (e, alpha), np.round(g, 3), "divided by the first:", np.round(g / g[0], 2))

if {"regression", "unroll", "drawings"} & set(parts):
    X = roll(); (P, T), C = reconstruct(X, 0.15, 3, 1, 0.05); L, M = cotangents(P, T); s = sheet(P); print("roll: V-E+F=%d, %d vertices, %d triangles" % (euler(C), len(P), len(T)))

if "regression" in parts:
    from scipy.interpolate import RBFInterpolator
    teste = X[6000:8000]; Bt = weights(teste, P, T, project)[1]; Mi = M.copy(); Mi.data = 1 / np.maximum(M.data, 1e-3 * M.data.mean()); L2 = L @ Mi @ L
    for w in (1.4, 2.2):
        r = np.random.default_rng(5); function = lambda s: np.cos(w * s[:, 0]) + np.cos(3 * s[:, 1]); vt = function(sheet(teste)); print("function cos(%g s) + cos(3 y)" % w)
        for q in (100, 200, 400):
            x = X[:q]; m = function(sheet(x)) + 0.1 * r.normal(size=q); B = weights(x, P, T, project)[1]; error = lambda p: np.sqrt(np.mean((p - vt)**2))
            nbr = min((error(m[cKDTree(x).query(teste, K)[1]].reshape(len(teste), -1).mean(1)), K) for K in (1, 2, 3, 4, 6, 8)); rbf = min((error(RBFInterpolator(x, m, smoothing=g)(teste)), g) for g in 10.0**np.arange(-4, 2))
            cell = min((error(Bt @ splu((B.T @ B + g * L).tocsc()).solve(B.T @ m)), g) for g in 10.0**np.arange(-3, 1)); c2 = min((error(Bt @ splu((B.T @ B + g * L2).tocsc()).solve(B.T @ m)), g) for g in 10.0**np.arange(-6, 0))
            print("%d measurements: neighbors in R^3 %.3f (K=%d); RBF in R^3 %.3f (%g); cells, first order %.3f (%g); second order %.3f (%g); deviation of the function %.2f" % (q, *nbr, *rbf, *cell, *c2, vt.std()), flush=True)

if "unroll" in parts:
    r = np.random.default_rng(1); i = r.choice(len(P), 60, replace=False); d = cdist(s[i], s[i]); W = mesh_edges(P, T); e = np.array([distance(P, T, j)[i] for j in i]); e = (e + e.T) / 2; g = dijkstra(W, directed=False, indices=i)[:, i]
    J = cKDTree(X).query(X[:4000], 1); Y = np.r_[P[i], X[:4000]]; dd, jj = cKDTree(Y).query(Y, 9); import scipy.sparse as sp; G = sp.csr_matrix((dd[:, 1:].ravel(), (np.repeat(np.arange(len(Y)), 8), jj[:, 1:].ravel())), shape=(len(Y),) * 2); iso = dijkstra(G, directed=False, indices=np.arange(60))[:, :60]
    def mds(D):
        J = np.eye(60) - 1 / 60; w, V = np.linalg.eigh(-J @ D**2 @ J / 2); Z = V[:, -2:] * np.sqrt(w[-2:]); A = s[i] - s[i].mean(0); U, _, Vt = np.linalg.svd(Z.T @ A); return np.sqrt(np.mean(np.sum((Z @ U @ Vt - A)**2, 1)))
    for name, D in (("heat", e), ("edges", g), ("graph of 4060 points, K=8", iso), ("R^3", cdist(P[i], P[i]))):
        k = d > 0.3; print("roll, distances by the %s: mean relative error %.4f, with sign %.4f; plane map, mean error %.4f" % (name, np.mean(np.abs(D - d)[k]) / d[k].mean(), np.mean((D - d)[k]) / d[k].mean(), mds(D)))

if "drawings" in parts:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    i = np.argmin(np.sum((s - [1.0, 0.7])**2, 1)); d = distance(P, T, i); w, U = eigenvalues(P, T, 6); print("eigenvalues of the roll:", np.round(w, 3), "sheet with sides %.3f and 1.4: %s" % (sheet(X).max(0)[0], np.round(np.sort([(np.pi * a / 5.97)**2 + (np.pi * b / 1.4)**2 for a in range(6) for b in range(3)])[:6], 3)))
    lu = splu((M + 0.02 * L).tocsc()); u = np.zeros(len(P)); u[i] = 1; tot = [M.diagonal() @ u]
    for _ in range(20):
        u = lu.solve(M @ u); tot.append(M.diagonal() @ u)
    print("total heat, steps 0, 1 and 20:", tot[0], tot[1], tot[-1], "smallest value", u.min())
    fig = plt.figure(figsize=(5.0, 2.0)); Q = P[:, [0, 2, 1]]; R = Q[T]; n = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; light = 0.6 + 0.4 * np.abs(n @ np.array([0.45, -0.35, 0.82]))
    med = lambda f: f[T].mean(1)
    for k, (f, embedding, name) in enumerate(((np.floor(med(d) / 0.4) * 0.4 / d.max(), "turbo", "distance"), (med(u) / u.max(), "inferno", "heat"), (0.5 + 0.5 * med(U[:, 1]) / np.abs(U[:, 1]).max(), "RdBu", "$\\varphi_2$"))):
        a = fig.add_subplot(1, 3, k + 1, projection="3d"); c = plt.get_cmap(embedding)(f)[:, :3] * light[:, None]; a.add_collection3d(Poly3DCollection(R, facecolors=c, edgecolors=c, linewidths=0.05, rasterized=True)); b, e = Q.min(0), Q.max(0); a.set(xlim=(b[0], e[0]), ylim=(b[1], e[1]), zlim=(b[2], e[2])); a.set_box_aspect(e - b, zoom=1.08); a.view_init(48, -70); a.set_axis_off(); a.set_title(name, fontsize=9, y=1.0)
    fig.subplots_adjust(wspace=0, left=0, right=1); fig.savefig(root / "Figures/roll_analysis.pdf"); plt.close()

if "exercises" in parts:
    # sphere: eigenvalues l(l+1), with multiplicity 2l+1
    for h in (0.2, 0.1):
        P, T = indexed(Mesh(lambda x: np.sum(x**2, 1, keepdims=True) - 1, 3, 1, h).traverse(np.array([[1.0, 0, 0]]))); w, U = eigenvalues(P, T, 16); print("sphere, h=%g:" % h, np.round(w, 3)); d = distance(P, T, 0); e = np.arccos(np.clip(P @ P[0] / np.linalg.norm(P, axis=1) / np.linalg.norm(P[0]), -1, 1)); print("   distances by the heat method: mean relative error %.4f" % (np.abs(d - e).mean() / e.mean()))
    # heat on the sphere starting from z: decays as exp(-2t)
    L, M = cotangents(P, T); u = P[:, 2].copy(); lu = splu((M + 0.01 * L).tocsc())
    for _ in range(50):
        u = lu.solve(M @ u)
    print("heat on the sphere, t=0.5: factor %.4f; continuous %.4f; implicit Euler %.4f" % (u @ (M @ P[:, 2]) / (P[:, 2] @ (M @ P[:, 2])), np.exp(-1), 1.02**-50))
