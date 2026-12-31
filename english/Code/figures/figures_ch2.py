"""Generates the figures and the numbers of the tables of Chapter 2."""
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
from shuffle import shuffle
from pca import pca
from mds import mds
from discriminant import discriminant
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


def angle_error(th):
    """Mean error of the angle read, in degrees, with the best origin and the best direction."""
    e = []
    for direction in (1, -1):
        d = np.exp(1j * (direction * th - ang))
        e.append(np.degrees(np.mean(np.abs(np.angle(d / np.mean(d))))))
    return min(e)


# the best line
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.0), layout="constrained")
P = rng.normal(size=(25, 2)) * [1.5, 0.45] @ np.array([[0.85, 0.53], [-0.53, 0.85]])
P -= P.mean(0)
w = pca(P, 1)[1][0]
for a, v in zip(ax, (w, np.array([np.cos(-0.35), np.sin(-0.35)]))):
    R = np.outer(P @ v, v)
    a.plot([-3.2 * v[0], 3.2 * v[0]], [-3.2 * v[1], 3.2 * v[1]], color=colors[1], lw=1.2)
    a.plot(np.c_[P[:, 0], R[:, 0]].T, np.c_[P[:, 1], R[:, 1]].T, color="0.6", lw=0.7)
    a.plot(*P.T, "o", ms=3, color=colors[0]); a.plot(*R.T, "o", ms=1.8, color=colors[1])
    a.set(aspect="equal", xlim=(-3.2, 3.2), ylim=(-2.1, 2.1)); frame(a)
    print("line: error %.2f, projections %.2f, total %.2f" % (np.sum((P - R)**2), np.sum(R**2), np.sum(P**2)))
fig.savefig(root / "Figures/line.pdf")

# spectra
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for a, (name, X) in zip(ax, (("rotating images", images), ("handwritten digits", digits))):
    s = pca(X, 1)[3]; f = s**2 / np.sum(s**2); F = np.cumsum(f)
    g = [pca(shuffle(X, rng), 1)[3]**2 / np.sum(s**2) for _ in range(5)]
    e = np.mean(g, axis=0)
    print(name, "fractions", np.round(f[:12], 4), "components for 50, 90, 95, 99%", [int(np.searchsorted(F, p) + 1) for p in (.5, .9, .95, .99)],
          "above the shuffled", int(np.argmax(f < np.max(g, axis=0))), "largest shuffled %.4f" % e[0], "cumulative 2, 10:", F[1].round(3), F[9].round(3))
    k = np.arange(1, 41)
    a.semilogy(k, f[:40], "o-", ms=2.4, lw=0.8, color=colors[0], label="data")
    a.semilogy(k, e[:40], "--", lw=1.1, color=colors[1], label="shuffled")
    a.set(xlabel="$k$"); a.set_title(name, fontsize=9); a.minorticks_off()
ax[0].set_ylabel("fraction of the variance"); ax[0].set_yticks([.1, .01, .001, 1e-4], ["10%", "1%", "0.1%", "0.01%"])
ax[1].set_yticks([.1, .01, .001], ["10%", "1%", "0.1%"]); ax[1].legend(fontsize=8, borderpad=0)
fig.savefig(root / "Figures/pca_spectrum.pdf")

# principal coordinates of the images
mean, V, Z, s = pca(images, 60)


def bar_images(th, p=32, edge=0.05):
    """Another letter L, with the stem on the axis of rotation and a short foot."""
    r = (np.arange(p) - (p - 1) / 2) / (p / 2); x, y_ = np.meshgrid(r, -r)
    deg = lambda u: 0.5 * (1 + np.tanh(u / edge)); fx = lambda u, a, b: deg(u - a) * deg(b - u)
    out = []
    for h in th:
        u = np.cos(h) * x + np.sin(h) * y_; v = -np.sin(h) * x + np.cos(h) * y_
        out.append(np.maximum(fx(u, -.12, .12) * fx(v, -.6, .6), fx(u, -.12, .4) * fx(v, -.6, -.36)).ravel())
    return np.array(out)


Zb = pca(bar_images(ang), 4)[2]
fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.45), layout="constrained")
for a, W, title in zip(ax, (Z[:, :2], Z[:, 2:4], Z[:, 4:6], Zb[:, :2]), ("1 and 2", "3 and 4", "5 and 6", "other letter, 1 and 2")):
    a.scatter(*W.T, c=ang, cmap="twilight", s=2.5, lw=0, rasterized=True); m = abs(W).max() * 1.1
    a.set(xlim=(-m, m), ylim=(-m, m), aspect="equal"); a.set_title(title, fontsize=8); frame(a)
    th = np.arctan2(W[:, 1], W[:, 0]); u = np.unwrap(th)
    print("pair", title, "turns %.2f error %.1f radius %.2f to %.2f" % ((u[-1] - u[0]) / 2 / np.pi, angle_error(th), np.hypot(*W.T).min(), np.hypot(*W.T).max()))
fig.savefig(root / "Figures/pairs.pdf")

# prediction by harmonics: 720 equally spaced angles, without noise
J = rotating_images(2 * np.pi * np.arange(720) / 720)
D2 = distances(J)**2
g = np.array([np.mean([D2[i, (i + j) % 720] for i in range(0, 720, 5)]) for j in range(720)])
print("dependence only on the difference: relative deviation", np.max([np.std([D2[i, (i + j) % 720] for i in range(0, 720, 5)]) / g[j] for j in range(5, 716, 5)]))
lam = np.array([-0.5 * np.sum(g * np.cos(2 * np.pi * h * np.arange(720) / 720)) for h in range(1, 12)])
print("harmonics: fraction of each one (two components)", np.round(2 * lam / (np.sum(pca(J, 1)[3]**2)), 4))
print("uniform spectrum", np.round(pca(J, 1)[3][:14]**2 / np.sum(pca(J, 1)[3]**2), 4))

# images of the directions and reconstruction
fig, ax = plt.subplots(2, 7, figsize=(4.8, 1.75), layout="constrained")
for j in range(7):
    v = mean if j == 0 else V[j - 1]; m = np.abs(v).max()
    ax[0, j].imshow(v.reshape(32, 32), cmap="gray_r" if j == 0 else "RdBu_r", vmin=0 if j == 0 else -m, vmax=1 if j == 0 else m)
    ax[0, j].set_title("mean" if j == 0 else "$v_%d$" % j, fontsize=8); frame(ax[0, j])
i = 100
for j, d in enumerate((1, 2, 4, 10, 20, 40, None)):
    x = images[i] if d is None else mean + Z[i, :d] @ V[:d]
    ax[1, j].imshow(x.reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
    ax[1, j].set_title("data point" if d is None else "$d=%d$" % d, fontsize=8); frame(ax[1, j])
fig.savefig(root / "Figures/directions.pdf")

# denoising
m, V2, Z2, s2 = pca(images, 200)
e = [np.sqrt(np.mean(np.sum((m + Z2[:, :d] @ V2[:d] - clean)**2, 1))) for d in range(1, 201)]
print("error with respect to the noise-free images: data point %.3f" % np.sqrt(np.mean(np.sum((images - clean)**2, 1))),
      {d: round(e[d - 1], 3) for d in (2, 4, 10, 20, 30, 40, 50, 60, 80, 100, 200)}, "best d", int(np.argmin(e)) + 1, min(e))
print("singular values / sqrt(q) above sigma(1+sqrt(n/q))", int(np.sum(s2 / np.sqrt(q) > 0.01 * (1 + np.sqrt(n / q)))), 0.01 * (1 + np.sqrt(n / q)))


# digits: neighbors with few coordinates and discriminant
def accuracy(A, B, ca, cb):
    Q = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1) - 2 * A @ B.T
    return np.mean(cb[Q.argmin(1)] == ca)


Zd = pca(digits, 64)[2]
for d in (1, 2, 3, 5, 10, 20, 30, 64):
    D = distances(Zd[:, :d]); np.fill_diagonal(D, np.inf)
    print("digits, d=%d: neighbor with the same digit %.3f, variance %.3f" % (d, np.mean(label[D.argmin(1)] == label), np.sum(Zd[:, :d]**2) / np.sum(Zd**2)))
r = {}
for k in range(20):
    o = np.random.default_rng(k).permutation(len(digits)); a, b = o[:1200], o[1200:]
    Y = digits[:, digits[a].std(0) > 0]
    W = discriminant(Y[a], label[a], 9); m, V, _, _ = pca(Y[a], 9)
    for d in (1, 2, 3, 5, 9):
        r.setdefault(d, []).append((accuracy((Y[b] - m) @ V[:d].T, (Y[a] - m) @ V[:d].T, label[b], label[a]),
                                    accuracy(Y[b] @ W[:, :d], Y[a] @ W[:, :d], label[b], label[a])))
print("PCA and discriminant, 20 random splits", {d: (np.mean(v, 0).round(3).tolist(), np.std(v, 0).round(3).tolist()) for d, v in r.items()})
o = np.random.default_rng(0).permutation(len(digits)); a, b = o[:1200], o[1200:]
Y = digits[:, digits[a].std(0) > 0]
W = discriminant(Y[a], label[a], 2); m, V, _, _ = pca(Y[a], 2)
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.4), layout="constrained")
for e_, U, title in zip(ax, ((Y[b] - m) @ V.T, (Y[b] - m) @ W), ("principal components", "discriminant")):
    e_.scatter(*U.T, s=0)
    for p, c in zip(U, label[b]):
        e_.text(*p, str(c), color=plt.cm.tab10(c), fontsize=5, ha="center", va="center")
    e_.set_title(title, fontsize=9); frame(e_)
fig.savefig(root / "Figures/digits_plane.pdf")

# Swiss roll
fig = plt.figure(figsize=(4.8, 2.2), layout="constrained")
a = fig.add_subplot(1, 2, 1, projection="3d")
a.scatter(*roll.T, c=t, cmap="viridis", s=1.5, lw=0, rasterized=True); a.view_init(12, -72); a.set(xticks=[], yticks=[], zticks=[])
mr, Vr, Zr, sr = pca(roll, 2)
b = fig.add_subplot(1, 2, 2); b.scatter(*Zr.T, c=t, cmap="viridis", s=2, lw=0, rasterized=True); b.set(aspect="equal"); frame(b)
fig.savefig(root / "Figures/roll.pdf")
D = distances(Zr); np.fill_diagonal(D, np.inf); v = D.argmin(1); D3 = distances(roll); np.fill_diagonal(D3, np.inf); v3 = D3.argmin(1)
print("roll: fractions", (sr**2 / np.sum(sr**2)).round(3), "neighbor in the plane with |dt|>pi: %.3f; in R3: %.3f" % (np.mean(abs(t - t[v]) > np.pi), np.mean(abs(t - t[v3]) > np.pi)),
      "directions", Vr.round(2).tolist())

# MDS and PCA; random projections
Q = pca(digits[:300], 3)[2]; M = mds(distances(digits[:300]), 3)
print("MDS and PCA: largest difference, up to signs", np.abs(np.abs(M) - np.abs(Q)).max())
D = distances(images)[np.triu_indices(q, 1)]
for d in (10, 50, 200, 800):
    G = rng.normal(size=(n, d)) / np.sqrt(d); c = distances(images @ G)[np.triu_indices(q, 1)] / D
    print("random d=%d: smallest %.2f largest %.2f deviation %.3f" % (d, c.min(), c.max(), c.std()))
    D1 = distances(digits @ rng.normal(size=(64, min(d, 64)))); np.fill_diagonal(D1, np.inf); print("   digits random d=%d neighbor %.3f" % (min(d, 64), np.mean(label[D1.argmin(1)] == label)))

# exercise: one plane for each digit
o = np.random.default_rng(0).permutation(len(digits)); a, b = o[:1200], o[1200:]
for d in (0, 2, 5, 10, 15, 20, 30):
    E = []
    for c in range(10):
        m, V, _, _ = pca(digits[a][label[a] == c], d); R = digits[b] - m
        E.append(np.sum(R**2, 1) - np.sum((R @ V.T)**2, 1))
    print("planes by class d=%d accuracy %.3f" % (d, np.mean(np.argmin(E, 0) == label[b])))
print("neighbor, same data: %.3f" % accuracy(digits[b], digits[a], label[b], label[a]))

# exercise: taller Swiss roll
for alt in (20, 40, 60, 100):
    X = roll * [1, alt / 20, 1]; _, V, Z, s = pca(X, 2)
    D = distances(Z); np.fill_diagonal(D, np.inf); v = D.argmin(1)
    print("height", alt, "fractions", (s**2 / np.sum(s**2)).round(2), "neighbor on another turn %.3f" % np.mean(abs(t - t[v]) > np.pi), "weight of the height", np.abs(V[:, 1]).round(2))

# exercise: moving bump
p = np.arange(200)
for rho in (0.1, 1, 2, 5, 10, 20, 40):
    X = np.exp(-(p[None, :] - np.linspace(50, 149, 100)[:, None])**2 / (2 * rho**2))
    s = pca(X, 1)[3]; print("breadth", rho, "components for 95%%: %d" % (np.searchsorted(np.cumsum(s**2) / np.sum(s**2), .95) + 1))
