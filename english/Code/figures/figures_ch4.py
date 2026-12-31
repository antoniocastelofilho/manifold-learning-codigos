"""Generates the figures and the numbers of the tables of Chapter 4."""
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
from graph import graph
from kernel_pca import kernel_pca
from isomap import isomap
from laplacian import laplacian
from lle import lle_matrix, smallest
from ltsa import ltsa_matrix
from graph_pca import graph_pca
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


parts = sys.argv[1:] or ["roll", "scale", "rings", "density", "digits", "images"]


def weights(D, K):
    W = np.isfinite(graph(D, K)) * 1.0
    np.fill_diagonal(W, 0)
    return W


def lap(W):
    return np.diag(W.sum(1)) - W


def goodness(Z, C):
    """Fraction of the variance of each column of C explained by an affine function of Z."""
    A = np.c_[np.ones(len(Z)), Z]
    E = C - A @ np.linalg.lstsq(A, C, rcond=None)[0]
    return 1 - np.sum(E**2, 0) / np.sum((C - C.mean(0))**2, 0)


def angle_error(Z, ang):
    """Mean error of the angle read, in degrees, with the best origin and the best direction."""
    th = np.arctan2(Z[:, 1], Z[:, 0]); e = []
    for direction in (1, -1):
        d = np.exp(1j * (direction * th - ang))
        e.append(np.degrees(np.mean(np.abs(np.angle(d / np.mean(d))))))
    return min(e)


def accuracy(Z):
    E = distances(Z); np.fill_diagonal(E, np.inf)
    return np.mean(label[E.argmin(1)] == label)


if "roll" in parts or "scale" in parts:
    D = distances(roll)
    s = 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)); s -= 0.5 * (1.5 * np.pi * np.sqrt(1 + 2.25 * np.pi**2) + np.arcsinh(1.5 * np.pi))
    C = np.c_[s, y]; print("sheet: length %.1f, height 20" % s.max())

if "scale" in parts:
    for K in (6, 10, 20, 30, 40, 60):
        W = weights(D, K); i, j = np.nonzero(np.triu(W))
        Zs = isomap(D, K, 2)[0], smallest(lle_matrix(roll, D, K), 2)[0], smallest(ltsa_matrix(roll, D, K, 2), 2)[0]
        E = laplacian(W, 8)[0]
        print("scale K=%d: %d edges, %d shortcuts; worst fit isomap, lle, ltsa, laplacian with 2 and 8:" % (K, len(i), np.sum(np.abs(t[i] - t[j]) > np.pi)),
              np.round([goodness(Z, C).min() for Z in (*Zs, E[:, :2], E)], 3))

if "roll" in parts:
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
    for a, K in zip(ax, (10, 60)):
        i, j = np.nonzero(np.triu(weights(D, K))); bad = np.abs(t[i] - t[j]) > np.pi
        print("graph K=%d: edges %d, shortcuts %d, longest edge %.2f" % (K, len(i), bad.sum(), D[i, j].max()))
        k = np.flatnonzero(~bad)[::max(1, len(i) // 6000)]
        for color, w, l in (("0.65", k, 0.3), (colors[1], np.flatnonzero(bad), 0.6)):
            a.plot(np.c_[roll[i[w], 0], roll[j[w], 0]].T, np.c_[roll[i[w], 2], roll[j[w], 2]].T, color=color, lw=l, zorder=1 if l < 0.5 else 3)
        a.scatter(roll[:, 0], roll[:, 2], c=t, s=2, cmap="viridis", lw=0, zorder=2)
        a.set(aspect="equal"); a.set_title("$K=%d$" % K, fontsize=9); frame(a)
    fig.savefig(root / "Figures/roll_graph.pdf")
    fig, ax = plt.subplots(2, 4, figsize=(4.8, 2.7), layout="constrained")
    for row, K in zip(ax, (10, 60)):
        Zs = {"Isomap": isomap(D, K, 2)[0], "LLE": smallest(lle_matrix(roll, D, K), 2)[0],
              "Laplacian": laplacian(weights(D, K), 2)[0], "LTSA": smallest(ltsa_matrix(roll, D, K, 2), 2)[0]}
        for a, (name, Z) in zip(row, Zs.items()):
            print("roll K=%d %s fit (s, y) = %.3f %.3f" % (K, name, *goodness(Z, C)))
            a.scatter(*Z.T, c=t, s=1.2, cmap="viridis", lw=0); frame(a)
            if K == 10: a.set_title(name, fontsize=9)
        row[0].set_ylabel("$K=%d$" % K)
    fig.savefig(root / "Figures/unrolling.pdf")
    Z, lam = laplacian(weights(D, 10), 8)
    print("1-lambda of the roll", np.round((1 - lam) * 1e4, 1), "fit with 8:", np.round(goodness(Z, C), 3), "y only with the 5th:", np.round([goodness(Z[:, [k]], C)[1] for k in range(8)], 2))
    fig, ax = plt.subplots(3, 1, figsize=(4.6, 2.6), layout="constrained", sharex=True)
    for a, k in zip(ax, (0, 1, 4)):
        a.scatter(s, y, c=Z[:, k], s=3, cmap="RdBu_r", lw=0); a.set(aspect="equal", yticks=[0, 20], ylabel=r"$\psi_{%d}$" % (k + 2))
    ax[-1].set_xlabel("length along the spiral")
    fig.savefig(root / "Figures/sheet_eigenvectors.pdf")
    for e in (1, 3, 10, 30):
        print("Gaussian kernel s=%d on the roll" % e, np.round(goodness(kernel_pca(np.exp(-D**2 / (2 * e**2)), 2)[0], C), 2))

if "rings" in parts:
    g = rng.uniform(0, 2 * np.pi, 400); r = np.r_[np.full(200, 1.0), np.full(200, 3.0)] + 0.12 * rng.normal(size=400)
    P = np.c_[r * np.cos(g), r * np.sin(g)]; D = distances(P)
    Z, mu = kernel_pca(np.exp(-D**2 / 2), 6)
    f = [abs(np.corrcoef(Z[:, k], np.arange(400) < 200)[0, 1]) for k in range(6)]
    print("rings: correlation of each component with the ring", np.round(f, 2))
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.2), layout="constrained")
    for w, color in ((slice(0, 200), colors[0]), (slice(200, 400), colors[1])):
        ax[0].plot(*P[w].T, "o", ms=2, color=color, mew=0); ax[1].plot(Z[w, 0], Z[w, 1], "o", ms=2, color=color, mew=0)
    ax[0].set(aspect="equal"); ax[0].set_title("data", fontsize=9); ax[1].set_title("kernel PCA", fontsize=9)
    ax[1].set(xlabel="coordinate 1", ylabel="coordinate 2")
    frame(ax[0]); ax[1].set(xticks=[], yticks=[])
    fig.savefig(root / "Figures/rings.pdf")

if "density" in parts:
    g = np.random.default_rng(3); th = g.uniform(0, 2 * np.pi, 20000)
    th = np.sort(th[g.uniform(size=20000) < (1 + 0.9 * np.cos(th)) / 1.9][:2000])
    P = np.c_[np.cos(th), np.sin(th)]; W = np.exp(-distances(P)**2 / (2 * 0.15**2))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75), layout="constrained")
    ax[0].plot(*(P * (1 + 0.03 * g.normal(size=2000))[:, None]).T, "o", ms=0.9, color=colors[0], mew=0)
    ax[0].set_title("data", fontsize=9)
    for a, alpha in zip(ax[1:], (0, 1)):
        Z, lam = laplacian(W, 2, alpha); Z = Z / np.sqrt(np.mean(Z**2, 0)); R = np.hypot(*Z.T)
        print("density alpha=%d: angle error %.2f degrees, radius from %.2f to %.2f" % (alpha, angle_error(Z, th), R.min(), R.max()))
        a.plot(*Z.T, "o", ms=0.9, color=colors[0], mew=0); a.set_title(r"$\alpha=%d$" % alpha, fontsize=9)
    for a in ax: a.set(aspect="equal"); frame(a)
    fig.savefig(root / "Figures/density.pdf")

if "digits" in parts:
    D = distances(digits); A = digits - digits.mean(0); m1 = np.linalg.norm(A, 2)**2
    L = lap(weights(D, 10)); T = sum(lap(weights(D, k)) / k for k in range(1, 11)); Zs = {}
    for name, H in (("one graph", L), ("ten scales", T)):
        lm = np.linalg.eigvalsh(H)[-1]
        for b in (0, 0.5, 0.8, 0.95, 0.99):
            Q, mu = graph_pca(A, H, b / (1 - b) * m1 / lm, 10); Zs[name, b] = Q
            print("digits", name, "beta=%.2f" % b, "accuracy d=2,3,5,10:", np.round([accuracy(Q[:, :d]) for d in (2, 3, 5, 10)], 3))
    B = laplacian(weights(D, 10), 10)[0]; print("digits laplacian", np.round([accuracy(B[:, :d]) for d in (2, 3, 5, 10)], 3))
    B = isomap(D, 10, 10)[0]; print("digits isomap", np.round([accuracy(B[:, :d]) for d in (2, 3, 5, 10)], 3))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.8), layout="constrained")
    for a, b in zip(ax, (0, 0.8, 0.99)):
        Q = Zs["one graph", b]; a.scatter(Q[:, 0], Q[:, 1], c=label, cmap="tab10", s=1.5, lw=0)
        for k in range(10): a.text(*np.median(Q[label == k, :2], 0), str(k), fontsize=8, weight="bold", ha="center", va="center")
        a.set_title(r"$\beta=%s$" % str(b), fontsize=9); frame(a)
    fig.savefig(root / "Figures/graph_pca.pdf")

if "images" in parts:
    e = np.random.default_rng(5).normal(size=clean.shape)
    for sg, X in ((0.01, images), (0.1, clean + 0.1 * e), (0.3, clean + 0.3 * e)):
        D = distances(X); K = 20; A = X - X.mean(0); W = weights(D, K); U = np.linalg.svd(A, full_matrices=False)[0]
        print("images s=%.2f K=%d: pca %.2f isomap %.2f laplacian %.2f lle %.2f ltsa %.2f" % (sg, K, angle_error(U, ang),
            angle_error(isomap(D, K, 2)[0], ang), angle_error(laplacian(W, 2)[0], ang), angle_error(smallest(lle_matrix(X, D, K), 2)[0], ang),
            angle_error(smallest(ltsa_matrix(X, D, K, 1), 2)[0], ang)))
    D = distances(images); print("isomap of the images, mu/|mu|:", np.round(isomap(D, 20, 2)[2][:6] / np.abs(isomap(D, 20, 2)[2]).sum(), 3))
