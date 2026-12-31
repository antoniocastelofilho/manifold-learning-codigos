"""Generates the figures and the numbers of the tables of Chapter 7.

Parts, on the command line: curve, torus4, torus6, comparison, mobius, pentagon, exercises."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from align import align
from codimension import build, overlapping, rotate, agreement, F, to_zeros, section, section_to_zeros, synchronize, local_values, pairs

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
parts = sys.argv[1:] or ["curve", "torus4", "torus6", "comparison", "mobius", "pentagon", "exercises"]
rms = lambda d: np.sqrt(np.mean(d**2))
two_pi = 2 * np.pi


def curve(t, a=0.44, w=2):
    """Closed curve that goes w times around a torus of radii 1 and a."""
    R = 1 + a * np.cos(w * t)
    return np.c_[R * np.cos(t), R * np.sin(t), a * np.sin(w * t)]


def holonomy(S, q=20000):
    """Angle, in degrees, with which a normal carried in parallel returns to the start."""
    X = S(np.linspace(0, two_pi, q + 1)); T = np.diff(X, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    v = np.cross(T[0], [0.3, 0.5, 0.8]); v /= np.linalg.norm(v); v0 = v
    for a in [*T[1:], T[0]]:
        v = v - (v @ a) * a; v /= np.linalg.norm(v)
    return np.degrees(np.arctan2(np.cross(v0, v) @ T[0], v @ v0))


def torus(t):
    """Product of circles of radius 1; t has one column for each one."""
    return np.stack([np.cos(t), np.sin(t)], 2).reshape(len(t), -1)


def torus_distance(x):
    return np.sqrt(np.sum((np.linalg.norm(x.reshape(len(x), -1, 2), axis=2) - 1)**2, 1))


def mobius(u, v):
    return np.stack([(1 + v * np.cos(u / 2)) * np.cos(u), (1 + v * np.cos(u / 2)) * np.sin(u), v * np.sin(u / 2)], 1)


def klein(u, v):
    return np.stack([(1 + 0.5 * np.cos(v)) * np.cos(u), (1 + 0.5 * np.cos(v)) * np.sin(u), 0.5 * np.sin(v) * np.cos(u / 2), 0.5 * np.sin(v) * np.sin(u / 2)], 1)


def pentagon(x):
    """The four equations of the pentagonal linkage and their derivatives."""
    q = len(x); p = np.concatenate([np.tile([1.0, 0], (q, 1)), x, np.zeros((q, 2))], 1).reshape(q, 5, 2); d = np.diff(p, axis=1); J = np.zeros((q, 4, 6))
    for i in range(4):
        if i < 3:
            J[:, i, 2 * i:2 * i + 2] += 2 * d[:, i]
        if i > 0:
            J[:, i, 2 * i - 2:2 * i] -= 2 * d[:, i]
    return np.sum(d * d, 2) - 1, J


def newton(x, steps=30):
    for _ in range(steps):
        g, J = pentagon(x); x = x - np.einsum("eak,ek->ea", np.linalg.pinv(J), g)
    return x


def normal(S, *u, e=1e-5):
    """Projectors onto the normal spaces of a parametrization, at each point."""
    D = []
    for i in range(len(u)):
        a = [c + e * (j == i) for j, c in enumerate(u)]; b = [c - e * (j == i) for j, c in enumerate(u)]; D.append((S(*a) - S(*b)) / 2 / e)
    Q = np.linalg.qr(np.stack(D, 2))[0]; return np.eye(Q.shape[1]) - Q @ Q.transpose(0, 2, 1)


def shift(y, Pn, s, r):
    """Points at distance s from y, in random normal directions."""
    v = np.einsum("eab,eb->ea", Pn, r.normal(size=y.shape)); return y + s * v / np.linalg.norm(v, axis=1)[:, None]


def versions(P, r):
    E, V = overlapping(P); k = P["N"].shape[2]; Q = [np.linalg.qr(r.normal(size=(k, k)))[0] for _ in P["c"]]; O, w = synchronize(P, E)
    return E, w, [("random", rotate(P, Q)), ("breadth", rotate(P, align(P["N"], V))), ("synchronized frames", rotate(P, O))]


def ratios(P, r, x, s):
    """|F(x)| / s with each choice of frames and |section| / s, with x at distance s from the manifold."""
    E, w, L = versions(P, r); return E, w, L, [np.linalg.norm(F(p, x), axis=1) / s for _, p in L] + [np.linalg.norm(section(P, x)[0], axis=1) / s]


if "curve" in parts:
    S = curve; print("holonomy of the curve: %.0f degrees" % holonomy(S)); r = np.random.default_rng(1); X = S(r.uniform(0, two_pi, 3000)); P = build(X, 1, 0.2)
    t = np.linspace(0, two_pi, 721)[:-1]; y = S(t); x = shift(y, normal(S, t), 0.05, r); E, w, L, q = ratios(P, r, x, 0.05); print(len(P["c"]), "supports; minima of |F|/d:", " ".join("%.3f" % a.min() for a in q))
    for name, p in L:
        c = agreement(p, E); print("  ", name, "violating pairs: %d of %d" % (np.sum(c <= 0), len(E)))
    fig = plt.figure(figsize=(4.8, 2.0)); s = np.linspace(0, two_pi, 400); C = S(s); b = np.unique(cKDTree(S(t)).query(P["p"])[1], return_index=True)[1]
    for j in (0, 1):
        a = fig.add_subplot(1, 2, j + 1, projection="3d"); a.plot(*C.T, c="0.5", lw=0.8); p = L[j][1]
        for l in (0, 1):
            a.quiver(*p["p"][b].T, *p["N"][b, :, l].T, length=0.3, color=colors[l], lw=0.8, arrow_length_ratio=0)
        a.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), zlim=(-0.6, 0.6)); a.set_box_aspect((1.45, 1.45, 0.6), zoom=1.25); a.view_init(50, -70); a.set_axis_off(); a.set_title(("PCA bases, at random", "bases aligned breadth first")[j], fontsize=8, y=1.0)
    fig.savefig(root / "Figures/curve_bases.pdf"); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.5), sharey=True)
    for a, z, name in zip(ax, q, ("random", "breadth first", "synchronized")):
        a.plot(t, z, c=colors[0], lw=0.8); a.set_title(name, fontsize=8); a.set(xticks=[0, np.pi, two_pi], ylim=(0, 1.15), xlabel="$t$"); a.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
    ax[0].set(yticks=[0, 0.5, 1], ylabel="$|F|/|v|$"); ax[0].set_yticklabels(["0", "0.5", "1"]); fig.savefig(root / "Figures/seam.pdf"); plt.close()


def errors(l, q, hs, sigmas, x):
    for sg in sigmas:
        r = np.random.default_rng(2); X = torus(r.uniform(0, two_pi, (q, l))) + sg * r.normal(size=(q, 2 * l))
        for h in hs:
            P = build(X, l, h); E, V = overlapping(P); P = rotate(P, align(P["N"], V)); z, s = to_zeros(P, x); d = torus_distance(z); b = s < 1e-6; v = agreement(P, E)
            print("torus in R^%d, noise %g, h=%g: %d supports, degree 2 in %.2f; %.4f of the pairs violate; converged %.3f; mean error %.5f, maximum %.5f" % (2 * l, sg, h, len(P["c"]), np.mean(P["degree"] == 2), np.mean(v <= 0), b.mean(), rms(d[b]), d[b].max()), flush=True)


if "torus4" in parts:
    r = np.random.default_rng(3); errors(2, 20000, (0.8, 0.4, 0.2, 0.1), (0, 0.01, 0.03), torus(r.uniform(0, two_pi, (1000, 2))))
    # the two terms of the theorem: error of the local functions on the manifold and misalignment
    X = torus(r.uniform(0, two_pi, (20000, 2)))
    for h in (0.6, 0.4, 0.2):
        P = build(X, 2, h); E, V = overlapping(P); P = rotate(P, align(P["N"], V)); y = torus(r.uniform(0, two_pi, (1000, 2))); i, j, w, ok = pairs(P, y); e = np.linalg.norm(local_values(P, y, i, j)[0], axis=1).max(); z, s = to_zeros(P, y)
        print("h=%g: eps=%.5f, maximum error %.5f, smallest agreement of neighbors %.3f" % (h, e, torus_distance(z).max(), agreement(P, E).min()))

if "torus6" in parts:
    r = np.random.default_rng(3); errors(3, 40000, (0.8, 0.6, 0.4), (0, 0.03), torus(r.uniform(0, two_pi, (500, 3))))


def compare(name, X, m, h, y, Pn, s, dist, fig=None):
    r = np.random.default_rng(5); P = build(X, m, h); x = shift(y, Pn, s, r); E, w, L, q = ratios(P, r, x, s)
    print(name, "h=%g, %d supports, %d pairs; violating:" % (h, len(P["c"]), len(E)), " ".join("%.4f" % np.mean(agreement(p, E) <= 0) for _, p in L), "; eigenvalues", np.round(w, 4))
    print("   |F|/d < 0.5 (random, breadth, synchronized, section):", " ".join("%.4f" % np.mean(a < 0.5) for a in q), "; minima", " ".join("%.3f" % a.min() for a in q))
    for n, (z, res) in [(n, to_zeros(p, x)) for n, p in L] + [("section", section_to_zeros(P, x)[:2])]:
        d = dist(z); b = res < 1e-6; print("  ", n, "converged %.3f, mean error %.5f, maximum %.4f" % (b.mean(), rms(d[b]), d[b].max()), flush=True)
    return x, L, q


def by_tree(S, a, b):
    u, v = np.meshgrid(a, b); u, v = u.ravel(), v.ravel(); A = cKDTree(S(u, v)); Pn = normal(S, u, v)

    def dist(x):
        d, i = A.query(np.where(np.isfinite(x), x, 1e3)); z = x - S(u[i], v[i]); return np.linalg.norm(np.einsum("eab,eb->ea", Pn[i], np.where(np.isfinite(z), z, 1e3)), axis=1)
    return dist


if "comparison" in parts:
    r = np.random.default_rng(4); t = r.uniform(0, two_pi, 3000); y = r.uniform(0, two_pi, 4000); s = np.linspace(0, two_pi, 20001)
    A = cKDTree(curve(s)); Ps = normal(curve, s); D = lambda x: (lambda i: np.linalg.norm(np.einsum("eab,eb->ea", Ps[i], x - curve(s[i])), axis=1))(A.query(np.nan_to_num(x, nan=1e3))[1])
    compare("curve", curve(t), 1, 0.2, curve(y), normal(curve, y), 0.05, D)
    f2 = lambda a, b: torus(np.c_[a, b]); a, b = r.uniform(0, two_pi, (2, 4000)); compare("torus in R^4", torus(r.uniform(0, two_pi, (20000, 2))), 2, 0.4, f2(a, b), normal(f2, a, b), 0.05, torus_distance)
    u, v = r.uniform(0, two_pi, (2, 20000)); a, b = r.uniform(0, two_pi, (2, 4000)); compare("Klein bottle", klein(u, v), 2, 0.2, klein(a, b), normal(klein, a, b), 0.05, by_tree(klein, np.linspace(0, two_pi, 900), np.linspace(0, two_pi, 500)))

if "mobius" in parts:
    r = np.random.default_rng(4); u, v = r.uniform(0, two_pi, 20000), r.uniform(-0.4, 0.4, 20000); g = np.linspace(0, two_pi, 241), np.linspace(-0.36, 0.36, 41); a, b = [c.ravel() for c in np.meshgrid(*g, indexing="ij")]
    x, L, q = compare("Mobius", mobius(u, v), 2, 0.2, mobius(a, b), normal(mobius, a, b), 0.05, by_tree(mobius, np.linspace(0, two_pi, 1200), np.linspace(-0.45, 0.45, 200)))
    fig = plt.figure(figsize=(4.8, 1.9)); M = mobius(a, b).reshape(241, 41, 3)
    for j, (z, name) in enumerate(((q[1], "breadth first"), (q[3], "no bases"))):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d"); z = np.nan_to_num(z.reshape(241, 41)); color = plt.get_cmap("Blues")(np.clip(1.15 - z, 0, 1)); ax.plot_surface(*M.transpose(2, 0, 1), facecolors=color, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, rasterized=True)
        ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), zlim=(-0.6, 0.6)); ax.set_box_aspect((1.45, 1.45, 0.6), zoom=1.25); ax.view_init(48, -60); ax.set_axis_off(); ax.set_title(name, fontsize=8, y=1.0)
    fig.savefig(root / "Figures/mobius_seam.pdf"); plt.close()

if "pentagon" in parts:
    r = np.random.default_rng(4); X = newton(1.3 * r.uniform(-1, 1, (40000, 6)) + [0.6, 0.4, 0.5, 0, 0, 0]); y = X[:3000]; J = pentagon(y)[1]
    D = lambda x: (lambda c: np.where(np.isfinite(x[:, 0]), np.linalg.norm(newton(c) - c, axis=1), np.nan))(np.where(np.isfinite(x), x, y[:1]))
    for h in (0.3, 0.2):
        compare("pentagon", X, 2, h, y, np.linalg.pinv(J) @ J, 0.05, D)

if "exercises" in parts:
    # the holonomy changes with the shape of the curve
    for a in (0.2, 0.3, 0.4, 0.5):
        print("a=%.1f:" % a, " ".join("w=%d: %.0f;" % (w, holonomy(lambda t: curve(t, a, w))) for w in (1, 2, 3)))
    # wrong dimension m on the torus in R^4
    r = np.random.default_rng(6); X = torus(r.uniform(0, two_pi, (20000, 2)))
    for m in (1, 2, 3):
        P = build(X, m, 0.4); E, V = overlapping(P); P = rotate(P, align(P["N"], V)); y = X[:1000]; z = np.linalg.norm(F(P, y), axis=1)
        print("m=%d: ratio of the flatness test, median %.4f; mean |F| at the data %.4f; %.4f violate" % (m, np.median(P["plane"]), rms(z), np.mean(agreement(P, E) <= 0)))
