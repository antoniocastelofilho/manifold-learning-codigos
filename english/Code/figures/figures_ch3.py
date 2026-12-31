"""Generates the figures and the numbers of the tables of Chapter 3."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from rotating_images import rotating_images
from distances import distances
from dimension_pca import dimension_pca
from dimension_distances import dimension_distances
from swiss_roll import swiss_roll

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]

# the data of Chapter 1, with the same random numbers, and the Swiss roll
rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
clean = rotating_images(ang)
images = clean + 0.01 * rng.normal(size=clean.shape)
file = np.load(root / "Code/data/digits.npz")
digits, label = file["X"].astype(float), file["y"]
roll, t, y = swiss_roll(2000, np.random.default_rng(2))
q, n = images.shape
rng = np.random.default_rng(7)


def frame(a):
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


def noise(X, sigma):
    return X + sigma * rng.normal(size=X.shape)


def ball(A, i, D, K):
    return A[np.argsort(D[i])[:K + 1]]


def mode(m):
    v, c = np.unique(m, return_counts=True)
    return v[c.argmax()], c.max() / len(m)


# a surface, a tangent plane and the normal
f = lambda x, y: 0.9 - 0.35 * x**2 - 0.2 * y**2 + 0.12 * x * y
p = np.array([0.35, -0.3]); z = f(*p)
gx, gy = -0.7 * p[0] + 0.12 * p[1], -0.4 * p[1] + 0.12 * p[0]
fig = plt.figure(figsize=(3.4, 2.5)); a = fig.add_subplot(projection="3d", computed_zorder=False)
u, v = np.meshgrid(np.linspace(-1.2, 1.2, 25), np.linspace(-1.2, 1.2, 25))
a.plot_surface(u, v, f(u, v), color="#9CC9E3", lw=0.2, edgecolor="white", alpha=1, zorder=1)
u, v = np.meshgrid([-0.55, 0.55], [-0.55, 0.55])
a.plot_surface(p[0] + u, p[1] + v, z + gx * u + gy * v + 0.01, color=colors[1], alpha=0.45, zorder=2)
N = np.array([-gx, -gy, 1]); N /= np.linalg.norm(N)
o = np.array([*p, z])
for w, name in ((N * 0.75, r"$N_p$"), (np.array([1, 0, gx]) * 0.5, None), (np.array([0, 1, gy]) * 0.5, None)):
    a.quiver(*o, *w, color="0.15", lw=1, arrow_length_ratio=0.15, zorder=3)
    if name: a.text(*(o + 1.12 * w), name, zorder=4)
a.text(*(o + [0.6, -0.5, 0.6 * gx - 0.5 * gy - 0.02]), r"$T_p$", zorder=4)
a.text(*(o + [-0.17, -0.05, 0.06]), r"$p$", zorder=4)
a.text(-1.15, -1.0, f(-1.15, -1.0) - 0.28, r"$\mathcal{M}$", zorder=4)
a.set_axis_off(); a.view_init(28, -62); a.set_box_aspect((1, 1, 0.55), zoom=1.45)
fig.savefig(root / "Figures/tangent.pdf")

# reach: tube and medial axis of a closed curve
from scipy.spatial import Voronoi
# two arcs of radius 1, joined by two arcs of radius 1 with the opposite curvature
H, cx = 1.5, np.sqrt(1.75)
a0 = np.linspace(-(np.pi - np.arctan2(H, cx)), np.pi - np.arctan2(H, cx), 1201)[:-1]
b0 = np.linspace(-np.arctan2(H, cx), -np.pi + np.arctan2(H, cx), 401)[:-1]
c = np.r_[np.c_[cx + np.cos(a0), np.sin(a0)], np.c_[np.cos(b0), H + np.sin(b0)]]
c = np.r_[c, -c]; m0 = len(c)
T = np.roll(c, -1, 0) - np.roll(c, 1, 0); T /= np.linalg.norm(T, axis=1)[:, None]
N = np.c_[-T[:, 1], T[:, 0]]
g = distances(c); h = np.abs((c[None] - c[:, None]) @ N[:, :, None])[:, :, 0]
g2 = g**2 / (2 * h + 1e-300); np.fill_diagonal(g2, np.inf)
rM = g2.min(); i, j = np.unravel_index(g2.argmin(), g2.shape)
dt = np.linalg.norm(np.roll(c, -1, 0) - np.roll(c, 1, 0), axis=1) / 2
kap = np.linalg.norm(np.roll(T, -1, 0) - np.roll(T, 1, 0), axis=1) / 2 / dt
print("curve: reach %.3f, smallest radius of curvature %.3f, half of the neck %.3f" % (rM, 1 / kap.max(), H - 1))
V = Voronoi(c); W = V.vertices
from matplotlib.path import Path as MplPath
d = np.sqrt(((W[:, None] - c[None])**2).sum(2))
sep = np.array([g[np.ix_(k, k)].max() for k in (np.argsort(d, axis=1)[:, :3])])
ok = (sep > 0.05) & (np.abs(W) < 2.6).all(1)
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
for a, radius in zip(ax, (0.6 * rM, None)):
    if radius:
        a.fill(*(c + radius * N).T, color="#F0D9C4"); a.fill(*(c - radius * N).T, color="#F0D9C4")
        a.fill(*(c + radius * N).T, color="white")
        for k in range(0, m0, 80):
            a.plot(*np.c_[c[k] - radius * N[k], c[k] + radius * N[k]], color=colors[1], lw=0.5)
    else:
        a.plot(*W[ok].T, ".", ms=1.6, color=colors[1])
        k = 1400; a.annotate("", c[k], (c[k][0], 0), arrowprops=dict(arrowstyle="<->", lw=0.8, shrinkA=0, shrinkB=0))
        a.text(0.07, 0.15, r"$r_{\mathcal{M}}$")
    a.plot(*np.r_[c, c[:1]].T, color=colors[0], lw=1.3)
    a.set(aspect="equal", xlim=(-2.65, 2.65), ylim=(-1.45, 1.45)); frame(a)
fig.savefig(root / "Figures/reach.pdf")

# the same point at three scales
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75), layout="constrained")
th = rng.uniform(0, 2 * np.pi, 30000); C = noise(np.c_[np.cos(th), np.sin(th)], 0.01)
for a, w, name in zip(ax, (0.02, 0.2, 2.1), ("small", "medium", "large")):
    k = (np.abs(C[:, 0]) < w) & (np.abs(C[:, 1] - (1 if w < 2 else 0)) < w)
    B = C[k]; B = B[:600] if w < 2 else B[:1500]
    a.plot(*B.T, "o", ms=1.4 if w > 0.02 else 2, color=colors[0], mew=0)
    a.set(aspect="equal", xlim=(-w, w), ylim=((1 if w < 2 else 0) - w, (1 if w < 2 else 0) + w))
    a.set_title(name + " scale", fontsize=9); frame(a)
fig.savefig(root / "Figures/scales.pdf")

# the seven data sets
q = 2000
a1, a2 = rng.uniform(0, 2 * np.pi, (2, q))
torus = np.c_[np.cos(a1), np.sin(a1), 0.6 * np.cos(a2), 0.6 * np.sin(a2)]
e = rng.normal(size=(2, q, 3)); e /= np.linalg.norm(e, axis=2, keepdims=True)
O = np.linalg.qr(rng.normal(size=(32, 32)))[0]
datasets = {"rotating images": (images, 1), "Swiss roll": (noise(roll, 0.3), 2),
    "torus, s=0.01": (noise(torus, 0.01), 2), "torus, s=0.05": (noise(torus, 0.05), 2),
    "S2 x S2": (noise(np.c_[e[0], e[1], np.zeros((q, 26))] @ O, 0.01), 4),
    "cube": (rng.random((q, 10)), 10), "digits": (digits, None)}
scale = (5, 10, 20, 40, 80, 160); curve = {}
for name, (X, m) in datasets.items():
    D = distances(X); idx = np.arange(0, len(X), max(1, len(X) // 300))
    P = {K: mode(dimension_pca(X, D, K, idx)) for K in scale[1:]}
    E = {K: dimension_distances(D, K) for K in (2, *scale)}
    curve[name] = P, E
    print("%-20s n=%4d q=%d pca" % (name, X.shape[1], len(X)), {K: "%d (%.0f%%)" % (a, 100 * b) for K, (a, b) in P.items()},
          "dist", {K: "%.1f" % v for K, v in E.items()})

# local spectrum of the images
D = distances(images); fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for K, color, mark in zip((10, 40, 160), colors, "os^"):
    S = np.array([np.linalg.svd((B := ball(images, i, D, K)) - B.mean(0), compute_uv=False)[:8] / np.sqrt(K + 1) for i in range(0, 720, 5)])
    ax[0].semilogy(range(1, 9), np.median(S, 0), mark + "-", ms=3, lw=1, color=color, label="$K=%d$" % K)
    radius = np.median(np.sort(D, 1)[:, K]); print("images K=%d radius %.2f, values" % (K, radius), np.round(np.median(S, 0)[:4], 3), "threshold %.3f" % (0.01 * (1 + np.sqrt(1024 / K))))
ax[0].set(xlabel="position $k$", ylabel="standard deviation along direction $k$", title="rotating images"); ax[0].legend()
Dt = distances(datasets["torus, s=0.05"][0]); X = datasets["torus, s=0.05"][0]
for K, color, mark in zip((10, 80, 640), colors, "os^"):
    S = np.array([np.linalg.svd((B := ball(X, i, Dt, K)) - B.mean(0), compute_uv=False) / np.sqrt(K + 1) for i in range(0, q, 10)])
    ax[1].semilogy(range(1, 5), np.median(S, 0), mark + "-", ms=3, lw=1, color=color, label="$K=%d$" % K)
    print("torus K=%d" % K, np.round(np.median(S, 0), 3), "radius %.2f" % np.median(np.sort(Dt, 1)[:, K]))
ax[1].set(xlabel="position $k$", xticks=range(1, 5), title=r"torus, $\sigma=0.05$", ylim=(0.02, 2)); ax[1].legend(ncol=3, fontsize=7, handlelength=1, columnspacing=0.8, loc="upper center")
ax[1].set(yticks=[0.1, 1]); ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
for a in ax: a.title.set_fontsize(9)
fig.savefig(root / "Figures/local_spectrum.pdf")

# dimension and scale
fig, ax = plt.subplots(1, 3, figsize=(4.8, 2.1), layout="constrained")
for a, name, t in zip(ax, ("rotating images", "torus, s=0.05", "digits"), ("images", r"torus, $\sigma=0.05$", "digits")):
    P, E = curve[name]
    a.semilogx(list(E), list(E.values()), "o-", ms=3, lw=1, color=colors[0], label="distances")
    a.semilogx(list(P), [v[0] for v in P.values()], "s--", ms=3, lw=1, color=colors[1], label="local PCA")
    if datasets[name][1]: a.axhline(datasets[name][1], color="0.6", lw=0.7, zorder=0)
    a.set(xlabel="$K$", title=t, xticks=[2, 10, 40, 160], xticklabels=[2, 10, 40, 160], ylim=(0, None)); a.minorticks_off(); a.title.set_fontsize(9)
ax[0].set_ylabel("dimension"); ax[0].legend(fontsize=8)
fig.savefig(root / "Figures/dimension_scale.pdf")

# removing the noise with the projection onto the clean curve
f = np.arange(14400) * 2 * np.pi / 14400; G = rotating_images(f); g2 = np.sum(G**2, 1)
for sg in (0.01, 0.1):
    I = clean + sg * np.random.default_rng(5).normal(size=clean.shape) if sg > 0.01 else images
    j = np.argmin(g2 - 2 * I @ G.T, axis=1)
    print("projection s=%.2f: before %.3f after %.4f" % (sg, np.sqrt(np.mean(np.sum((I - clean)**2, 1))), np.sqrt(np.mean(np.sum((G[j] - clean)**2, 1)))))

# error of the tangent plane of the torus and the scale
for sg in (0.0, 0.01, 0.05):
    X = noise(torus, sg); D = distances(X); row = []
    for K in (5, 10, 20, 40, 80, 160, 320):
        e = []
        for i in range(0, q, 10):
            B = ball(X, i, D, K); V = np.linalg.svd(B - B.mean(0))[2][:2]
            T = np.array([[-np.sin(a1[i]), np.cos(a1[i]), 0, 0], [0, 0, -np.sin(a2[i]), np.cos(a2[i])]])
            e.append(np.linalg.norm(V.T @ V - T.T @ T))
        row.append("%d: %.3f (r=%.2f)" % (K, np.mean(e), np.median(np.sort(D, 1)[:, K])))
    print("tangent s=%.2f" % sg, row)
