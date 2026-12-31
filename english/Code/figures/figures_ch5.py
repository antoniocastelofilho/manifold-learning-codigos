"""Generates the figures and the numbers of the tables of Chapter 5.

Parts, on the command line: roll, torus, images, digits (they compute and store
the maps in Code/data/maps_*.npz), noise, clusters, leakage, theory, exercises, figures.
Uses scikit-learn (t-SNE) and umap-learn."""
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from rotating_images import rotating_images
from swiss_roll import swiss_roll
from distances import distances
from graph import graph
from pca import pca
from kernel_pca import kernel_pca
from isomap import isomap
from lle import lle_matrix, smallest
from laplacian import laplacian
from graph_pca import graph_pca
from affinities import affinities
from tsne import tsne
from trustworthiness import trustworthiness

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
datasets = ["roll", "torus", "images", "digits"]
parts = sys.argv[1:] or datasets + ["noise", "clusters", "leakage", "theory", "exercises", "figures"]
K = 10


def frame(a):
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


def data(name):
    """The data and the color of each point."""
    if name == "roll":
        X, t, y = swiss_roll(2000, np.random.default_rng(2)); return X, t
    if name == "torus":
        u, v = np.random.default_rng(6).uniform(0, 2 * np.pi, (2, 2000))
        return np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), np.cos(u + v) / 2, np.sin(u + v) / 2], u
    if name == "images":
        rng = np.random.default_rng(1); ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
        L = rotating_images(ang); return L + 0.01 * rng.normal(size=L.shape), ang
    a = np.load(root / "Code/data/digits.npz"); return a["X"].astype(float), a["y"]


def lap(D, K):
    W = np.isfinite(graph(D, K)) * 1.0
    np.fill_diagonal(W, 0)
    return np.diag(W.sum(1)) - W


def tsne_map(X, seed=0, start_cells="pca", perp=30):
    from sklearn.manifold import TSNE
    return TSNE(2, perplexity=perp, init=start_cells, random_state=seed).fit_transform(X).astype(float)


def umap_map(X, seed=0, start_cells="spectral", nbr=15):
    import umap
    return umap.UMAP(n_neighbors=nbr, init=start_cells, random_state=seed).fit_transform(X).astype(float)


def topological(X, D, beta=0.8):
    A = X - X.mean(0); L = sum(lap(D, k) / k for k in range(1, 11))
    return graph_pca(A, L, beta / (1 - beta) * np.linalg.norm(A, 2)**2 / np.linalg.eigvalsh(L)[-1], 2)[0]


def accuracy(E, y):
    E = E.copy(); np.fill_diagonal(E, np.inf); return np.mean(y[E.argmin(1)] == y)


def common_neighbors(E, F):
    """Mean fraction of the K neighbors common to two maps."""
    a, b = (np.argsort(M, axis=1)[:, 1:K + 1] for M in (E, F))
    return np.mean([len(np.intersect1d(i, j)) / K for i, j in zip(a, b)])


def measure(rot, D, Geo, edge_list, Z, color, name):
    E = distances(Z); T, C = trustworthiness(D, E, K); iu = np.triu_indices(len(D), 1); s = slice(None, None, 7)
    e = E[edge_list]
    print("%-10s %-22s T %.3f C %.3f  rho(D) %.2f rho(geod) %.2f  tears %.2f%%%s" % (name, rot, T, C, spearmanr(D[iu][s], E[iu][s])[0],
        spearmanr(Geo[iu][s], E[iu][s])[0], 100 * np.mean(e > E.max() / 4), "  accuracy %.3f" % accuracy(E, color) if name == "digits" else ""), flush=True)
    return E


for name in datasets:
    if name not in parts:
        continue
    X, color = data(name); D = distances(X); q = len(X); L = lap(D, K)
    edge_list = np.nonzero(np.triu(-L, 1)); Geo = isomap(D, K, 2)[1]
    Zs = {"PCA": pca(X, 2)[2], "kernel PCA": kernel_pca(np.exp(-D**2 / 2 / np.median(D)**2), 2)[0],
          "topological PCA": topological(X, D), "Isomap": isomap(D, K, 2)[0], "LLE": smallest(lle_matrix(X, D, K), 2)[0],
          "Laplacian": laplacian(np.diag(np.diag(L)) - L, 2)[0], "t-SNE": tsne_map(X), "UMAP": umap_map(X)}
    print(name, "%d points, %d edges" % (q, len(edge_list[0])))
    if name == "digits":
        print("accuracy with all the variables %.3f" % accuracy(D, color))
    for r, Z in Zs.items():
        measure(r, D, Geo, edge_list, Z, color, name)
    store = dict(Zs)
    if name in ("torus", "digits"):
        for f, rot in ((tsne_map, "t-SNE"), (umap_map, "UMAP")):
            es = []
            for s in (1, 2):
                Z = f(X, s, "random"); store["%s %d" % (rot, s)] = Z; es.append(measure("%s, start %d" % (rot, s), D, Geo, edge_list, Z, color, name))
            print("  neighbors common to the two seeds: %.2f; correlation of the distances %.2f" % (common_neighbors(*es), spearmanr(es[0].ravel()[::13], es[1].ravel()[::13])[0]))
        for p in (5, 100):
            store["t-SNE p%d" % p] = Z = tsne_map(X, perp=p); measure("t-SNE, perplexity %d" % p, D, Geo, edge_list, Z, color, name)
    np.savez_compressed(root / ("Code/data/maps_%s.npz" % name), color=color, edge_list=np.array(edge_list, np.int32), **{k: np.float32(v) for k, v in store.items()})

if "noise" in parts:
    X = np.random.default_rng(3).normal(size=(500, 50)); D = distances(X)
    Zs = [pca(X, 2)[2], tsne_map(X, 0, "pca", 30), tsne_map(X, 0, "pca", 2), umap_map(X, nbr=3)]
    fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.35))
    for a, Z, r in zip(ax, Zs, ("PCA", "t-SNE, $P=30$", "t-SNE, $P=2$", "UMAP, $K=3$")):
        a.scatter(*Z.T, s=1.2, c=colors[0], lw=0); a.set_title(r, fontsize=8); frame(a)
        print("noise", r, "T %.3f C %.3f" % trustworthiness(D, distances(Z), K))
    fig.savefig(root / "Figures/noise_maps.pdf"); plt.close()

if "clusters" in parts:
    rng = np.random.default_rng(4); c = np.zeros((3, 10)); c[1, 0], c[2, 0] = 15, 100
    s = np.array([1, 3, 1]); g = np.repeat([0, 1, 2], 200)
    X = c[g] + s[g, None] * rng.normal(size=(600, 10))
    def radius(Z, k): return np.sqrt(np.mean(np.sum((Z[g == k] - Z[g == k].mean(0))**2, 1)))
    def dist(Z, i, j): return np.linalg.norm(Z[g == i].mean(0) - Z[g == j].mean(0))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75))
    for a, (r, Z) in zip(ax, (("PCA", pca(X, 2)[2]), ("t-SNE", tsne_map(X)), ("UMAP", umap_map(X)))):
        print("clusters", r, "radius B/A %.2f; distance AC/AB %.2f" % (radius(Z, 1) / radius(Z, 0), dist(Z, 0, 2) / dist(Z, 0, 1)))
        a.scatter(*Z.T, s=2, c=np.array(colors)[g], lw=0); a.set_title(r, fontsize=8); frame(a); a.set_aspect("equal", "datalim")
        for k in range(3):
            a.annotate("ABC"[k], Z[g == k].mean(0), ha="center", va="center", fontsize=9, weight="bold",
                       bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none", alpha=0.8))
    print("data: radius %.2f; distance %.2f" % (radius(X, 1) / radius(X, 0), dist(X, 0, 2) / dist(X, 0, 1)))
    fig.savefig(root / "Figures/map_clusters.pdf"); plt.close()

if "leakage" in parts:
    rng = np.random.default_rng(0); res = []
    def choose(X, y): return np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / X.std(0))[:20]
    def predict(X, y, T):
        c = [X[y == k].mean(0) for k in (0, 1)]
        return np.sum((T - c[1])**2, 1) < np.sum((T - c[0])**2, 1)
    for _ in range(50):
        X = rng.normal(size=(100, 2000)); y = rng.permutation(np.repeat([0, 1], 50)); S = choose(X, y); a = np.zeros(2)
        for te in rng.permutation(100).reshape(5, 20):
            tr = np.setdiff1d(np.arange(100), te)
            for j, s in enumerate((S, choose(X[tr], y[tr]))):
                a[j] += np.mean(predict(X[np.ix_(tr, s)], y[tr], X[np.ix_(te, s)]) == y[te]) / 5
        res.append(a)
    print("leakage: choice with all %.2f (sd %.2f); only with the training set %.2f (sd %.2f)" % tuple(np.c_[np.mean(res, 0), np.std(res, 0)].ravel()))

if "theory" in parts:
    for q in (50, 200, 800):
        h = 2 * np.pi / q; th = (np.arange(q) + 0.25) * h; D = np.abs(th[:, None] - th); D = np.minimum(D, 2 * np.pi - D)
        f = np.minimum(th, 2 * np.pi - th); r = np.random.default_rng(0).normal(size=q)
        print("circle q=%d, K=2:" % q, *["%s %.4f %.4f;" % ((n,) + trustworthiness(D, np.abs(z[:, None] - z), 2)) for n, z in (("cut", th), ("fold", f), ("random", r))])
    X = np.random.default_rng(0).normal(size=(150, 5)); P = affinities(distances(X), 30); q = 150
    Y = np.random.default_rng(1).normal(size=(q, 2)); Y -= Y.mean(0); L = np.diag(P.sum(1)) - P; s = 1e-4
    G = (tsne(P, s * Y, steps=1, rate=1e-3) - s * Y) / (-1e-3 * s)
    print("gradient near zero: relative error %.1e" % (np.abs(G - 4 * (12 * L @ Y - Y / (q - 1))).max() / np.abs(G).max()))
    X, y = data("digits"); D = distances(X); P = affinities(D, 30); nu = np.linalg.eigvalsh(np.diag(P.sum(1)) - P)
    print("digits: waves that grow with e=12: %d; with e=1: %d; of %d" % (np.sum(12 * nu[1:] < 1 / (len(X) - 1)), np.sum(nu[1:] < 1 / (len(X) - 1)), len(X) - 1))
    Z = pca(X, 2)[2]; Z = tsne(P, 1e-4 * Z / Z[:, 0].std()); E = distances(Z)
    print("tsne of the book, digits: T %.3f C %.3f accuracy %.3f" % (*trustworthiness(D, E, K), accuracy(E, y)))

if "exercises" in parts:
    X, u = data("torus"); D = distances(X); L = lap(D, K); W = np.diag(np.diag(L)) - L
    for d in range(1, 6):
        print("ex. 5.12, torus, d=%d:" % d, *["%s T %.3f C %.3f;" % ((r,) + trustworthiness(D, distances(Z), K)) for r, Z in
              (("PCA", pca(X, d)[2]), ("Isomap", isomap(D, K, d)[0]), ("Laplacian", laplacian(W, d)[0]))])
    X = np.random.default_rng(5).normal(size=(1500, 3)); X /= np.linalg.norm(X, axis=1)[:, None]; D = distances(X)
    edge_list = np.nonzero(np.triu(-lap(D, K), 1)); Geo = isomap(D, K, 2)[1]
    for r, Z in (("PCA", pca(X, 2)[2]), ("Isomap", isomap(D, K, 2)[0]), ("t-SNE", tsne_map(X)), ("UMAP", umap_map(X))):
        measure(r, D, Geo, edge_list, Z, None, "ex. 5.13")
    from sklearn.manifold import TSNE
    X, ang = data("images"); D = distances(X)
    for s in range(3):
        Z = TSNE(1, init="random", random_state=s).fit_transform(X).astype(float); z = Z[:, 0]
        print("ex. 5.14, start %d: T %.4f C %.4f" % ((s,) + trustworthiness(D, distances(Z), K)), "cuts:", np.sum(np.abs(np.diff(np.r_[z, z[0]])) > np.ptp(z) / 20))
    X, y = data("digits"); D = distances(X); M = np.load(root / "Code/data/maps_digits.npz")
    for k in (5, 10, 50, 200):
        print("ex. 5.15, K=%d:" % k, *["%s T %.3f C %.3f;" % ((m,) + trustworthiness(D, distances(M[m].astype(float)), k)) for m in ("PCA", "Laplacian", "t-SNE", "UMAP")])
    E = distances(topological(X, D, 0.99)); print("topological PCA, beta=0.99: T %.3f C %.3f accuracy %.3f" % (*trustworthiness(D, E, K), accuracy(E, y)))

if "figures" in parts:
    M = {c: np.load(root / ("Code/data/maps_%s.npz" % c)) for c in datasets}
    met = ["PCA", "kernel PCA", "topological PCA", "Isomap", "LLE", "Laplacian", "t-SNE", "UMAP"]
    embedding = {"roll": "viridis", "torus": "twilight", "images": "twilight", "digits": "tab10"}
    fig, ax = plt.subplots(8, 4, figsize=(4.8, 7.0), gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for j, c in enumerate(datasets):
        for i, m in enumerate(met):
            a = ax[i, j]; a.scatter(*M[c][m].T, s=0.7, c=M[c]["color"], cmap=embedding[c], lw=0, rasterized=True); frame(a)
            if j == 0: a.set_ylabel(m.replace(" PCA", "\nPCA"), fontsize=7.5)
            if i == 0: a.set_title({"roll": "Swiss roll"}.get(c, c), fontsize=8)
    fig.savefig(root / "Figures/eight_methods.pdf"); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75)); T = M["torus"]; i, j = T["edge_list"]
    for a, m in zip(ax, ("PCA", "t-SNE", "UMAP")):
        Z = T[m]; l = np.linalg.norm(Z[i] - Z[j], axis=1); lim = distances(Z).max() / 4; r = l > lim
        a.scatter(*Z.T, s=1.3, c=T["color"], cmap="twilight", lw=0, rasterized=True)
        a.plot(np.c_[Z[i[r], 0], Z[j[r], 0]].T, np.c_[Z[i[r], 1], Z[j[r], 1]].T, c=colors[1], lw=0.25, alpha=0.6, rasterized=True)
        frame(a); a.set_title(m, fontsize=8); print("torus", m, "torn edges %d of %d" % (r.sum(), len(r)))
    fig.savefig(root / "Figures/torn_torus.pdf"); plt.close()
    S = []
    for m in ("t-SNE", "t-SNE 1", "t-SNE 2"):
        Z = T[m].astype(float); S.append(np.linalg.norm(Z[i] - Z[j], axis=1) > distances(Z).max() / 4)
    print("torn edges in common:", [(S[a] & S[b]).sum() for a, b in ((0, 1), (0, 2), (1, 2))], "of", [x.sum() for x in S])
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75)); T = M["digits"]
    for a, m, r in zip(ax, ("t-SNE p5", "t-SNE", "t-SNE p100"), (5, 30, 100)):
        a.scatter(*T[m].T, s=1.0, c=T["color"], cmap="tab10", lw=0, rasterized=True); frame(a); a.set_title("$P=%d$" % r, fontsize=8)
        for k in range(10):
            a.annotate(str(k), np.median(T[m][T["color"] == k], 0), ha="center", va="center", fontsize=8, weight="bold", bbox=dict(boxstyle="circle,pad=0.1", fc="white", ec="none", alpha=0.75))
    fig.savefig(root / "Figures/tsne_perplexity.pdf"); plt.close()
    r = np.linspace(0, 6, 200)
    fig, a = plt.subplots(figsize=(3.0, 1.6)); a.plot(r, np.exp(-r**2), c=colors[0]); a.plot(r, 1 / (1 + r**2), c=colors[1])
    a.set(xlabel="distance $r$", yticks=[0, 0.5, 1], ylim=(0, 1.02), xlim=(0, 6)); a.text(1.1, 0.02, "$e^{-r^2}$", color=colors[0], ha="right"); a.text(2.2, 0.25, "$1/(1+r^2)$", color=colors[1])
    a.set_yticklabels(["0", "0.5", "1"]); fig.savefig(root / "Figures/tails.pdf"); plt.close()
