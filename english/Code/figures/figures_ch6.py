"""Generates the figures and the numbers of the tables of Chapter 6.

Parts, on the command line: weights, orientation, order, robustness, tree, hermite,
torus (with the noise: torus 0.002), surface, exercises. The part surface uses scikit-image."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from normals import normals
from partition import fit, evaluate, weight
from hermite import hermite, evaluate_hermite
from local_rbf import fit_rbf, evaluate_parts, shifted_rbf
from adaptive import part, tree

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
nums = [float(a) for a in sys.argv[1:] if a[0].isdigit()]
parts = [a for a in sys.argv[1:] if not a[0].isdigit()] or ["weights", "orientation", "order", "robustness", "tree", "hermite", "torus", "surface", "exercises"]


def frame(a):
    a.set(xticks=[], yticks=[], aspect="equal")
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


def plain(a):
    a.xaxis.set_major_formatter(lambda x, _: "%g" % x)


def clover(t):
    R = 1 + 0.25 * np.cos(3 * t); return np.c_[R * np.cos(t), R * np.sin(t)]


def normal(S, t, e=1e-6):
    T = S(t + e) - S(t - e); N = np.c_[T[:, 1], -T[:, 0]]; return N / np.linalg.norm(N, axis=1)[:, None]


def distance(S, x):
    """Distance from x to the curve S, exact up to rounding."""
    s = np.linspace(0, 2 * np.pi, 20001); t = s[cKDTree(S(s)).query(x)[1]]; e = 1e-5
    for _ in range(4):
        P = S(t); a = (S(t + e) - S(t - e)) / 2 / e; b = (S(t + e) - 2 * P + S(t - e)) / e**2
        t = t - np.sum((P - x) * a, 1) / (np.sum(a * a, 1) + np.sum((P - x) * b, 1))
    return np.linalg.norm(x - S(t), axis=1)


def grid(X, h):
    """Centers of the cubes of side h with data and the radius of the supports."""
    n = X.shape[1]; I = np.unique(np.floor(X / h).astype(int), axis=0); return (I + 0.5) * h, 0.75 * np.sqrt(n) * h


def to_zeros(F, x, steps=5, e=1e-5):
    """Takes the points x to the zeros of F, along the gradient."""
    for _ in range(steps):
        f = F(x); G = np.stack([(F(x + e * u) - F(x - e * u)) / 2 / e for u in np.eye(x.shape[1])], 1)
        x = x - (f / np.sum(G * G, 1))[:, None] * G
    return x


def rms(d):
    return np.sqrt(np.mean(d**2))


def level(F, a, L, m=260, **k):
    s = np.linspace(-L, L, m); G = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2); V = F(G).reshape(m, m)
    a.contour(s, s, V, [0], **k); return s, V


def components(F, L=1.5, m=300):
    from skimage.measure import find_contours
    s = np.linspace(-L, L, m); G = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2); return len(find_contours(F(G).reshape(m, m), 0))


if "weights" in parts:
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 1.6)); x = np.linspace(0, 4, 600); c = np.arange(0, 5); R = 0.9
    W = np.stack([weight(np.abs(x - a) / R) for a in c]); W /= W.sum(0); f = lambda x: 0.6 + 0.35 * np.sin(1.7 * x)
    for k in range(5):
        color = colors[k % 3]; ax[0].plot(x, W[k], c=color)
        i = np.abs(x - c[k]) < R; ax[1].plot(x[i], f(c[k]) + 0.595 * np.cos(1.7 * c[k]) * (x[i] - c[k]), c=color, lw=0.9)
    ax[1].plot(x, sum(W[k] * (f(c[k]) + 0.595 * np.cos(1.7 * c[k]) * (x - c[k])) for k in range(5)), c="k", lw=1.6)
    ax[0].set(yticks=[0, 0.5, 1], xlabel="$x$"); ax[0].set_yticklabels(["0", "0.5", "1"]); ax[1].set(yticks=[], xlabel="$x$")
    fig.savefig(root / "Figures/partition_line.pdf"); plt.close()

if "orientation" in parts:
    r = np.random.default_rng(0); t = np.sort(r.uniform(0, 2 * np.pi, 70)); X = clover(t) + 0.01 * r.normal(size=(70, 2))
    N = normals(X, cKDTree(X).query(X, 6)[1]); N *= np.sign(np.sum(N * normal(clover, t))); S = N * r.choice([-1, 1], (70, 1))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.7))
    C, R = grid(X, 0.35)
    for a, M in zip(ax, (S, N, None)):
        a.plot(*X.T, ".", ms=2.2, c="k")
        if M is not None:
            a.quiver(*X.T, *M.T, color=colors[1], width=0.006, scale=7, headwidth=4)
    P = [part(X, N, c, R, 2) for c in C]; s = np.linspace(-1.5, 1.5, 260); G = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2); V = evaluate(P, G).reshape(260, 260)
    ax[2].contourf(s, s, V, [-9, 0, 9], colors=["#cfe3f1", "#f6e3d3"]); ax[2].contour(s, s, V, [0], colors=colors[0], linewidths=1.2)
    for a in ax:
        frame(a); a.set(xlim=(-1.45, 1.6), ylim=(-1.5, 1.5))
    fig.savefig(root / "Figures/orientation.pdf"); plt.close()
    b = 0.3; E = lambda t: np.c_[np.cos(t), b * np.sin(t)]
    for q in (400, 1600):
        for sg in (0, 0.05, 0.1, 0.2, 0.3, 0.5):
            L = []
            for s in range(20):
                r = np.random.default_rng(s); t = r.uniform(0, 2 * np.pi, q); X = E(t) + sg * b * b * r.normal(size=(q, 2))
                a = np.mean(np.sum(normals(X, cKDTree(X).query(X, 10)[1]) * normal(E, t), 1) > 0); L.append(max(a, 1 - a))
            print("ellipse q=%d, noise/reach %.2f: right on average %.3f; samples with 99%% or more: %d of 20" % (q, sg, np.mean(L), np.sum(np.array(L) >= 0.99)))

if "order" in parts:
    r = np.random.default_rng(0); t = r.uniform(0, 2 * np.pi, 4000); X = clover(t); N = normal(clover, t); x0 = clover(np.linspace(0, 6.28, 1000)); hs = np.array([0.4, 0.2, 0.1, 0.05])
    fig, a = plt.subplots(figsize=(3.0, 2.1))
    for g in (1, 2, 3):
        e = []
        for h in hs:
            C, R = grid(X, h); P = [fit(X, N, c, R, g) for c in C]; e.append(rms(distance(clover, to_zeros(lambda x: evaluate(P, x), x0))))
        e = np.array(e); print("degree %d:" % g, " ".join("%.1e" % v for v in e), "; mean order %.2f" % (np.log2(e[0] / e[-1]) / 3))
        a.loglog(hs, e, "o-", ms=3.5, c=colors[g - 1]); a.text(0.42, e[0], "degree %d" % g, color=colors[g - 1], va="center")
    a.set(xlabel="$h$", ylabel="error", xticks=hs, xlim=(0.042, 0.75)); a.minorticks_off(); plain(a); fig.savefig(root / "Figures/order.pdf"); plt.close()

if "robustness" in parts:
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.7)); tot = np.zeros((2, 2), int)
    for s in range(40):
        r = np.random.default_rng(s); t = r.uniform(0, 2 * np.pi, 60); X = clover(t) + 0.01 * r.normal(size=(60, 2)); N = normal(clover, t); C, R = grid(X, 0.35)
        for i, g in enumerate((3, 2)):
            for j, te in enumerate((False, True)):
                P = [part(X, N, c, R, g, te) for c in C]; k = components(lambda x: evaluate(P, x)); tot[i, j] += k > 1
                if s == 5 and (i, j) != (1, 0):
                    a = ax[{(0, 0): 0, (0, 1): 1, (1, 1): 2}[i, j]]; level(lambda x: evaluate(P, x), a, 1.5, colors=colors[0], linewidths=1.1)
                    a.plot(*X.T, ".", ms=2.2, c="k"); frame(a); a.set_title(("degree 3, no tests", "degree up to 3, with tests", "degree up to 2, with tests")[ax.tolist().index(a)], fontsize=8)
    print("samples, out of 40, with extra components: degree 3 without %d, with %d; degree 2 without %d, with %d" % tuple(tot.ravel()))
    fig.savefig(root / "Figures/robustness.pdf"); plt.close()

if "tree" in parts:
    b = 0.08; E = lambda t: np.c_[np.cos(t), b * np.sin(t)]; t = np.random.default_rng(0).uniform(0, 2 * np.pi, 3000); X = E(t); N = normal(E, t); x0 = E(np.linspace(0, 2 * np.pi, 1000))
    tr = cKDTree(E(np.linspace(0, 2 * np.pi, 400001))); fig, ax = plt.subplots(2, 1, figsize=(4.8, 2.0))
    cases = [("h=%g" % h, [part(X, N, c, 0.75 * 2**0.5 * h, 2) for c in grid(X, h)[0]]) for h in (0.4, 0.2, 0.1, 0.05, 0.025)]
    cases += [("tol=%g" % tol, [Q for c in grid(X, 0.8)[0] for Q in tree(X, N, c, 0.8, tol, 6)]) for tol in (1e-3, 1e-4)]
    for name, P in cases:
        d = tr.query(to_zeros(lambda x: evaluate(P, x), x0))[0]; print("thin ellipse", name, "supports %d, mean error %.1e, maximum %.1e, radii %.3f to %.3f" % (len(P), rms(d), d.max(), min(p[1] for p in P), max(p[1] for p in P)))
        if name in ("h=0.1", "tol=0.001"):
            a = ax[int(name[0] == "t")]
            for p in P:
                a.add_patch(plt.Circle(p[0], p[1], fc="none", ec=colors[1], lw=0.35))
            a.plot(*E(np.linspace(0, 7, 900)).T, c=colors[0], lw=1); frame(a); a.set(xlim=(-1.12, 1.12), ylim=(-0.21, 0.21))
    fig.savefig(root / "Figures/tree.pdf"); plt.close()

if "hermite" in parts:
    x0 = clover(np.linspace(0, 2 * np.pi, 1000)); fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.7))
    for q in (9, 12, 24, 48):
        t = np.linspace(0, 2 * np.pi, q + 1)[:-1] + 0.1; X = clover(t); N = normal(clover, t); co = hermite(X, N); F = {"Hermite": lambda x: evaluate_hermite(x, X, co)}
        F.update({"shift %g" % e: shifted_rbf(X, N, e) for e in (0.2, 0.05)})
        for name, f in F.items():
            d = distance(clover, to_zeros(f, x0)); print("q=%d %s: mean error %.1e, maximum %.1e" % (q, name, rms(d), d.max()))
        if q == 9:
            for a, (name, f) in zip(ax[1:], (("shifted points", F["shift 0.2"]), ("Hermite", F["Hermite"]))):
                a.plot(*x0.T, c="0.65", lw=2.2); level(f, a, 1.5, colors=colors[0], linewidths=1); a.set_title(name, fontsize=8)
            ax[0].plot(*x0.T, c="0.65", lw=2.2); ax[0].set_title("data", fontsize=8)
            for a in ax:
                a.plot(*X.T, ".", ms=4, c="k"); a.quiver(*X.T, *N.T, color=colors[1], width=0.007, scale=6); frame(a); a.set(xlim=(-1.45, 1.6), ylim=(-1.5, 1.5))
    fig.savefig(root / "Figures/hermite.pdf"); plt.close()


def torus(u, v):
    a = 0.35 * (1 + 0.08 * np.sin(12 * u)); return np.stack([(1 + a * np.cos(v)) * np.cos(u), (1 + a * np.cos(v)) * np.sin(u), a * np.sin(v)], 1)


def torus_normal(u, v, e=1e-5):
    n = np.cross(torus(u + e, v) - torus(u - e, v), torus(u, v + e) - torus(u, v - e)); return n / np.linalg.norm(n, axis=1)[:, None]


def torus_distance(x, e=1e-6):
    g = np.linspace(0, 2 * np.pi, 500, endpoint=False); U, V = [a.ravel() for a in np.meshgrid(g, g)]
    i = cKDTree(torus(U, V)).query(x)[1]; u, v = U[i].copy(), V[i].copy()
    for _ in range(8):
        P = torus(u, v); a, b, r = (torus(u + e, v) - P) / e, (torus(u, v + e) - P) / e, x - P
        A, B, C = np.sum(a * a, 1), np.sum(a * b, 1), np.sum(b * b, 1); p, s = np.sum(a * r, 1), np.sum(b * r, 1); D = A * C - B * B
        u += (C * p - B * s) / D; v += (A * s - B * p) / D
    return np.linalg.norm(x - torus(u, v), axis=1)


def sample(sg, q=30000):
    r = np.random.default_rng(7); u, v = r.uniform(0, 2 * np.pi, (2, q)); X = torus(u, v) + sg * r.normal(size=(q, 3)); Ne = torus_normal(u, v)
    N = normals(X, cKDTree(X).query(X, 30)[1]); s = np.sum(N * Ne, 1); N *= np.sign(np.sum(s))
    print("torus, noise %g: normals with the right direction %.4f; mean angle error %.1f degrees" % (sg, max(np.mean(s > 0), np.mean(s < 0)), np.degrees(np.mean(np.arccos(np.minimum(np.abs(s), 1))))))
    return X, N, Ne


methods = [("quadrics", 0, None), ("RBF", 0, False), ("Hermite, estimated normals", 0, True), ("Hermite, exact normals", 1, True)]


def build(X, NN, h, herm):
    C, R = grid(X, h); T = cKDTree(X); L = []
    for c in C:
        i = T.query_ball_point(c, R); L.append(fit_rbf(X[i], NN[i], c, R, 1 if herm is None else 16, 1e9 if herm is None else 1e-5, bool(herm)))
    return L


if "torus" in parts:
    for sg in nums or (0.002, 0.01):
        X, N, Ne = sample(sg); x0 = torus(*np.random.default_rng(8).uniform(0, 2 * np.pi, (2, 1500)))
        for h in (0.4, 0.3, 0.2, 0.1):
            for name, k, herm in methods:
                P = build(X, (N, Ne)[k], h, herm); d = torus_distance(to_zeros(lambda x: evaluate_parts(P, x), x0, 4)); print("noise %g, h=%g, %d supports, %s: mean error %.5f, maximum %.4f" % (sg, h, len(P), name, rms(d), d.max()), flush=True)

if "surface" in parts:
    from skimage.measure import marching_cubes
    from scipy.ndimage import binary_erosion
    X, N, Ne = sample(0.002); m = (128, 128, 48); L = np.array([1.5, 1.5, 0.5]); g = [np.linspace(-a, a, k) for a, k in zip(L, m)]; G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    fig = plt.figure(figsize=(4.8, 1.9)); from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for j, (name, k, herm) in enumerate(methods[:2]):
        P = build(X, (N, Ne)[k], 0.3, herm); V = np.full(len(G), np.nan); i = cKDTree([p[0] for p in P]).query(G)[0] < P[0][1]; V[i] = evaluate_parts(P, G[i]); V = V.reshape(m)
        v, f, *_ = marching_cubes(np.nan_to_num(V, nan=1), 0, spacing=2 * L / (np.array(m) - 1), mask=binary_erosion(np.isfinite(V), np.ones((3, 3, 3)))); v -= L; e = torus_distance(v); ar = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        print("surface", name, "V-E+F = %d; mean error %.4f, maximum %.4f" % (len(v) - len(ar) + len(f), rms(e), e.max()))
        a = fig.add_subplot(1, 2, j + 1, projection="3d"); T = v[f]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; light = 0.45 + 0.55 * np.abs(n @ np.array([0.3, -0.4, 0.86]))
        color = plt.get_cmap("YlOrBr")(np.clip(e[f].mean(1) / 0.02, 0, 1))[:, :3] * light[:, None]; a.add_collection3d(Poly3DCollection(T, facecolors=color, edgecolors=color, linewidths=0.05, rasterized=True))
        a.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(-0.6, 0.6)); a.set_box_aspect((1.1, 1.1, 0.6), zoom=1.45); a.view_init(48, -60); a.set_axis_off(); a.set_title(name, fontsize=8, y=1.0)
    fig.savefig(root / "Figures/wavy_torus.pdf"); plt.close()

if "exercises" in parts:
    b = 0.3; E = lambda t: np.c_[np.cos(t), b * np.sin(t)]
    for K in (10, 20, 40, 80, 160):
        L = []
        for s in range(20):
            r = np.random.default_rng(s); t = r.uniform(0, 2 * np.pi, 1600); X = E(t) + 0.3 * b * b * r.normal(size=(1600, 2))
            a = np.mean(np.sum(normals(X, cKDTree(X).query(X, K)[1]) * normal(E, t), 1) > 0); L.append(max(a, 1 - a))
        print("ellipse q=1600, noise/reach 0.30, K=%d: right on average %.3f; samples with 99%% or more: %d of 20" % (K, np.mean(L), np.sum(np.array(L) >= 0.99)))
    r = np.random.default_rng(1); t = r.uniform(0, 2 * np.pi, 4000); x0 = clover(np.linspace(0, 6.28, 1000)); N = normal(clover, t); Z = r.normal(size=(4000, 2))
    for sg in (0.003, 0.03):
        for g in (1, 2):
            e = []
            for h in (0.8, 0.4, 0.2, 0.1, 0.05):
                X = clover(t) + sg * Z; C, R = grid(X, h); P = [part(X, N, c, R, g) for c in C]; z = to_zeros(lambda x: evaluate(P, x), x0); i = np.isfinite(z[:, 0]); e.append((rms(distance(clover, z[i])), np.sum(~i)))
            print("clover with noise %g, degree %d, h=0.8 to 0.05:" % (sg, g), " ".join("%.4f (%d outside)" % v for v in e))
    for name, X in (("octahedron, 6 points", np.r_[np.eye(3), -np.eye(3)]), ("cube, 8 points", np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T / 3**0.5)):
        co = hermite(X, X); x = r.normal(size=(3000, 3)); x /= np.linalg.norm(x, axis=1)[:, None]; z = to_zeros(lambda x: evaluate_hermite(x, X, co), x)
        d = np.abs(np.linalg.norm(z, axis=1) - 1); print("Hermite sphere,", name, "mean error %.4f, maximum %.4f" % (rms(d), d.max()))
