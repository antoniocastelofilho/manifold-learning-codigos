"""Gera as figuras e os números das tabelas do capítulo 5.

Partes, na linha de comando: rolo, toro, imagens, algarismos (calculam e guardam
os mapas em Codigos/dados/mapas_*.npz), ruido, grupos, vazamento, teoria, exercicios, figuras.
Usa scikit-learn (t-SNE) e umap-learn."""
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from imagens_rotacao import imagens_rotacao
from rolo_suico import rolo_suico
from distancias import distancias
from grafo import grafo
from pca import pca
from pca_nucleo import pca_nucleo
from isomap import isomap
from lle import matriz_lle, menores
from laplaciano import laplaciano
from pca_grafo import pca_grafo
from afinidades import afinidades
from tsne import tsne
from confianca import confianca

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
conjuntos = ["rolo", "toro", "imagens", "algarismos"]
partes = sys.argv[1:] or conjuntos + ["ruido", "grupos", "vazamento", "teoria", "exercicios", "figuras"]
K = 10


def moldura(a):
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


def dados(nome):
    """Os dados e a cor de cada ponto."""
    if nome == "rolo":
        X, t, y = rolo_suico(2000, np.random.default_rng(2)); return X, t
    if nome == "toro":
        u, v = np.random.default_rng(6).uniform(0, 2 * np.pi, (2, 2000))
        return np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), np.cos(u + v) / 2, np.sin(u + v) / 2], u
    if nome == "imagens":
        rng = np.random.default_rng(1); ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
        L = imagens_rotacao(ang); return L + 0.01 * rng.normal(size=L.shape), ang
    a = np.load(raiz / "Codigos/dados/digitos.npz"); return a["X"].astype(float), a["y"]


def lap(D, K):
    W = np.isfinite(grafo(D, K)) * 1.0
    np.fill_diagonal(W, 0)
    return np.diag(W.sum(1)) - W


def mapa_tsne(X, semente=0, inicio="pca", perp=30):
    from sklearn.manifold import TSNE
    return TSNE(2, perplexity=perp, init=inicio, random_state=semente).fit_transform(X).astype(float)


def mapa_umap(X, semente=0, inicio="spectral", viz=15):
    import umap
    return umap.UMAP(n_neighbors=viz, init=inicio, random_state=semente).fit_transform(X).astype(float)


def topologica(X, D, beta=0.8):
    A = X - X.mean(0); L = sum(lap(D, k) / k for k in range(1, 11))
    return pca_grafo(A, L, beta / (1 - beta) * np.linalg.norm(A, 2)**2 / np.linalg.eigvalsh(L)[-1], 2)[0]


def acerto(E, y):
    E = E.copy(); np.fill_diagonal(E, np.inf); return np.mean(y[E.argmin(1)] == y)


def viz_comuns(E, F):
    """Fração média dos K vizinhos comuns a dois mapas."""
    a, b = (np.argsort(M, axis=1)[:, 1:K + 1] for M in (E, F))
    return np.mean([len(np.intersect1d(i, j)) / K for i, j in zip(a, b)])


def mede(rot, D, Gam, ares, Z, cor, nome):
    E = distancias(Z); T, C = confianca(D, E, K); iu = np.triu_indices(len(D), 1); s = slice(None, None, 7)
    e = E[ares]
    print("%-10s %-22s T %.3f C %.3f  rho(D) %.2f rho(geod) %.2f  rasgos %.2f%%%s" % (nome, rot, T, C, spearmanr(D[iu][s], E[iu][s])[0],
        spearmanr(Gam[iu][s], E[iu][s])[0], 100 * np.mean(e > E.max() / 4), "  acerto %.3f" % acerto(E, cor) if nome == "algarismos" else ""), flush=True)
    return E


for nome in conjuntos:
    if nome not in partes:
        continue
    X, cor = dados(nome); D = distancias(X); q = len(X); L = lap(D, K)
    ares = np.nonzero(np.triu(-L, 1)); Gam = isomap(D, K, 2)[1]
    Zs = {"PCA": pca(X, 2)[2], "PCA com núcleo": pca_nucleo(np.exp(-D**2 / 2 / np.median(D)**2), 2)[0],
          "PCA topológica": topologica(X, D), "Isomap": isomap(D, K, 2)[0], "LLE": menores(matriz_lle(X, D, K), 2)[0],
          "laplaciano": laplaciano(np.diag(np.diag(L)) - L, 2)[0], "t-SNE": mapa_tsne(X), "UMAP": mapa_umap(X)}
    print(nome, "%d dados, %d arestas" % (q, len(ares[0])))
    if nome == "algarismos":
        print("acerto com todas as variáveis %.3f" % acerto(D, cor))
    for r, Z in Zs.items():
        mede(r, D, Gam, ares, Z, cor, nome)
    guarda = dict(Zs)
    if nome in ("toro", "algarismos"):
        for f, rot in ((mapa_tsne, "t-SNE"), (mapa_umap, "UMAP")):
            es = []
            for s in (1, 2):
                Z = f(X, s, "random"); guarda["%s %d" % (rot, s)] = Z; es.append(mede("%s, início %d" % (rot, s), D, Gam, ares, Z, cor, nome))
            print("  vizinhos comuns entre as duas sementes: %.2f; correlação das distâncias %.2f" % (viz_comuns(*es), spearmanr(es[0].ravel()[::13], es[1].ravel()[::13])[0]))
        for p in (5, 100):
            guarda["t-SNE p%d" % p] = Z = mapa_tsne(X, perp=p); mede("t-SNE, perplexidade %d" % p, D, Gam, ares, Z, cor, nome)
    np.savez_compressed(raiz / ("Codigos/dados/mapas_%s.npz" % nome), cor=cor, ares=np.array(ares, np.int32), **{k: np.float32(v) for k, v in guarda.items()})

if "ruido" in partes:
    X = np.random.default_rng(3).normal(size=(500, 50)); D = distancias(X)
    Zs = [pca(X, 2)[2], mapa_tsne(X, 0, "pca", 30), mapa_tsne(X, 0, "pca", 2), mapa_umap(X, viz=3)]
    fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.35))
    for a, Z, r in zip(ax, Zs, ("PCA", "t-SNE, $P=30$", "t-SNE, $P=2$", "UMAP, $K=3$")):
        a.scatter(*Z.T, s=1.2, c=cores[0], lw=0); a.set_title(r, fontsize=8); moldura(a)
        print("ruído", r, "T %.3f C %.3f" % confianca(D, distancias(Z), K))
    fig.savefig(raiz / "Figuras/ruido_mapas.pdf"); plt.close()

if "grupos" in partes:
    rng = np.random.default_rng(4); c = np.zeros((3, 10)); c[1, 0], c[2, 0] = 15, 100
    s = np.array([1, 3, 1]); g = np.repeat([0, 1, 2], 200)
    X = c[g] + s[g, None] * rng.normal(size=(600, 10))
    def raio(Z, k): return np.sqrt(np.mean(np.sum((Z[g == k] - Z[g == k].mean(0))**2, 1)))
    def dist(Z, i, j): return np.linalg.norm(Z[g == i].mean(0) - Z[g == j].mean(0))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75))
    for a, (r, Z) in zip(ax, (("PCA", pca(X, 2)[2]), ("t-SNE", mapa_tsne(X)), ("UMAP", mapa_umap(X)))):
        print("grupos", r, "raio B/A %.2f; distância AC/AB %.2f" % (raio(Z, 1) / raio(Z, 0), dist(Z, 0, 2) / dist(Z, 0, 1)))
        a.scatter(*Z.T, s=2, c=np.array(cores)[g], lw=0); a.set_title(r, fontsize=8); moldura(a); a.set_aspect("equal", "datalim")
        for k in range(3):
            a.annotate("ABC"[k], Z[g == k].mean(0), ha="center", va="center", fontsize=9, weight="bold",
                       bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none", alpha=0.8))
    print("dados: raio %.2f; distância %.2f" % (raio(X, 1) / raio(X, 0), dist(X, 0, 2) / dist(X, 0, 1)))
    fig.savefig(raiz / "Figuras/grupos_mapas.pdf"); plt.close()

if "vazamento" in partes:
    rng = np.random.default_rng(0); res = []
    def escolhe(X, y): return np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / X.std(0))[:20]
    def preve(X, y, T):
        c = [X[y == k].mean(0) for k in (0, 1)]
        return np.sum((T - c[1])**2, 1) < np.sum((T - c[0])**2, 1)
    for _ in range(50):
        X = rng.normal(size=(100, 2000)); y = rng.permutation(np.repeat([0, 1], 50)); S = escolhe(X, y); a = np.zeros(2)
        for te in rng.permutation(100).reshape(5, 20):
            tr = np.setdiff1d(np.arange(100), te)
            for j, s in enumerate((S, escolhe(X[tr], y[tr]))):
                a[j] += np.mean(preve(X[np.ix_(tr, s)], y[tr], X[np.ix_(te, s)]) == y[te]) / 5
        res.append(a)
    print("vazamento: escolha com todos %.2f (dp %.2f); só com o treino %.2f (dp %.2f)" % tuple(np.c_[np.mean(res, 0), np.std(res, 0)].ravel()))

if "teoria" in partes:
    for q in (50, 200, 800):
        h = 2 * np.pi / q; th = (np.arange(q) + 0.25) * h; D = np.abs(th[:, None] - th); D = np.minimum(D, 2 * np.pi - D)
        f = np.minimum(th, 2 * np.pi - th); r = np.random.default_rng(0).normal(size=q)
        print("círculo q=%d, K=2:" % q, *["%s %.4f %.4f;" % ((n,) + confianca(D, np.abs(z[:, None] - z), 2)) for n, z in (("corte", th), ("dobra", f), ("acaso", r))])
    X = np.random.default_rng(0).normal(size=(150, 5)); P = afinidades(distancias(X), 30); q = 150
    Y = np.random.default_rng(1).normal(size=(q, 2)); Y -= Y.mean(0); L = np.diag(P.sum(1)) - P; s = 1e-4
    G = (tsne(P, s * Y, passos=1, taxa=1e-3) - s * Y) / (-1e-3 * s)
    print("gradiente perto de zero: erro relativo %.1e" % (np.abs(G - 4 * (12 * L @ Y - Y / (q - 1))).max() / np.abs(G).max()))
    X, y = dados("algarismos"); D = distancias(X); P = afinidades(D, 30); nu = np.linalg.eigvalsh(np.diag(P.sum(1)) - P)
    print("algarismos: ondas que crescem com e=12: %d; com e=1: %d; de %d" % (np.sum(12 * nu[1:] < 1 / (len(X) - 1)), np.sum(nu[1:] < 1 / (len(X) - 1)), len(X) - 1))
    Z = pca(X, 2)[2]; Z = tsne(P, 1e-4 * Z / Z[:, 0].std()); E = distancias(Z)
    print("tsne do livro, algarismos: T %.3f C %.3f acerto %.3f" % (*confianca(D, E, K), acerto(E, y)))

if "exercicios" in partes:
    X, u = dados("toro"); D = distancias(X); L = lap(D, K); W = np.diag(np.diag(L)) - L
    for d in range(1, 6):
        print("ex. 5.12, toro, d=%d:" % d, *["%s T %.3f C %.3f;" % ((r,) + confianca(D, distancias(Z), K)) for r, Z in
              (("PCA", pca(X, d)[2]), ("Isomap", isomap(D, K, d)[0]), ("laplaciano", laplaciano(W, d)[0]))])
    X = np.random.default_rng(5).normal(size=(1500, 3)); X /= np.linalg.norm(X, axis=1)[:, None]; D = distancias(X)
    ares = np.nonzero(np.triu(-lap(D, K), 1)); Gam = isomap(D, K, 2)[1]
    for r, Z in (("PCA", pca(X, 2)[2]), ("Isomap", isomap(D, K, 2)[0]), ("t-SNE", mapa_tsne(X)), ("UMAP", mapa_umap(X))):
        mede(r, D, Gam, ares, Z, None, "ex. 5.13")
    from sklearn.manifold import TSNE
    X, ang = dados("imagens"); D = distancias(X)
    for s in range(3):
        Z = TSNE(1, init="random", random_state=s).fit_transform(X).astype(float); z = Z[:, 0]
        print("ex. 5.14, início %d: T %.4f C %.4f" % ((s,) + confianca(D, distancias(Z), K)), "cortes:", np.sum(np.abs(np.diff(np.r_[z, z[0]])) > np.ptp(z) / 20))
    X, y = dados("algarismos"); D = distancias(X); M = np.load(raiz / "Codigos/dados/mapas_algarismos.npz")
    for k in (5, 10, 50, 200):
        print("ex. 5.15, K=%d:" % k, *["%s T %.3f C %.3f;" % ((m,) + confianca(D, distancias(M[m].astype(float)), k)) for m in ("PCA", "laplaciano", "t-SNE", "UMAP")])
    E = distancias(topologica(X, D, 0.99)); print("PCA topológica, beta=0,99: T %.3f C %.3f acerto %.3f" % (*confianca(D, E, K), acerto(E, y)))

if "figuras" in partes:
    M = {c: np.load(raiz / ("Codigos/dados/mapas_%s.npz" % c)) for c in conjuntos}
    met = ["PCA", "PCA com núcleo", "PCA topológica", "Isomap", "LLE", "laplaciano", "t-SNE", "UMAP"]
    mapa = {"rolo": "viridis", "toro": "twilight", "imagens": "twilight", "algarismos": "tab10"}
    fig, ax = plt.subplots(8, 4, figsize=(4.8, 7.0), gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for j, c in enumerate(conjuntos):
        for i, m in enumerate(met):
            a = ax[i, j]; a.scatter(*M[c][m].T, s=0.7, c=M[c]["cor"], cmap=mapa[c], lw=0, rasterized=True); moldura(a)
            if j == 0: a.set_ylabel(m.replace("PCA ", "PCA\n"), fontsize=7.5)
            if i == 0: a.set_title({"rolo": "rolo suíço"}.get(c, c), fontsize=8)
    fig.savefig(raiz / "Figuras/oito_metodos.pdf"); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75)); T = M["toro"]; i, j = T["ares"]
    for a, m in zip(ax, ("PCA", "t-SNE", "UMAP")):
        Z = T[m]; l = np.linalg.norm(Z[i] - Z[j], axis=1); lim = distancias(Z).max() / 4; r = l > lim
        a.scatter(*Z.T, s=1.3, c=T["cor"], cmap="twilight", lw=0, rasterized=True)
        a.plot(np.c_[Z[i[r], 0], Z[j[r], 0]].T, np.c_[Z[i[r], 1], Z[j[r], 1]].T, c=cores[1], lw=0.25, alpha=0.6, rasterized=True)
        moldura(a); a.set_title(m, fontsize=8); print("toro", m, "arestas rasgadas %d de %d" % (r.sum(), len(r)))
    fig.savefig(raiz / "Figuras/toro_rasgado.pdf"); plt.close()
    S = []
    for m in ("t-SNE", "t-SNE 1", "t-SNE 2"):
        Z = T[m].astype(float); S.append(np.linalg.norm(Z[i] - Z[j], axis=1) > distancias(Z).max() / 4)
    print("arestas rasgadas em comum:", [(S[a] & S[b]).sum() for a, b in ((0, 1), (0, 2), (1, 2))], "de", [x.sum() for x in S])
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75)); T = M["algarismos"]
    for a, m, r in zip(ax, ("t-SNE p5", "t-SNE", "t-SNE p100"), (5, 30, 100)):
        a.scatter(*T[m].T, s=1.0, c=T["cor"], cmap="tab10", lw=0, rasterized=True); moldura(a); a.set_title("$P=%d$" % r, fontsize=8)
        for k in range(10):
            a.annotate(str(k), np.median(T[m][T["cor"] == k], 0), ha="center", va="center", fontsize=8, weight="bold", bbox=dict(boxstyle="circle,pad=0.1", fc="white", ec="none", alpha=0.75))
    fig.savefig(raiz / "Figuras/tsne_perplexidade.pdf"); plt.close()
    r = np.linspace(0, 6, 200)
    fig, a = plt.subplots(figsize=(3.0, 1.6)); a.plot(r, np.exp(-r**2), c=cores[0]); a.plot(r, 1 / (1 + r**2), c=cores[1])
    a.set(xlabel="distância $r$", yticks=[0, 0.5, 1], ylim=(0, 1.02), xlim=(0, 6)); a.text(1.1, 0.02, "$e^{-r^2}$", color=cores[0], ha="right"); a.text(2.2, 0.25, "$1/(1+r^2)$", color=cores[1])
    a.set_yticklabels(["0", "0,5", "1"]); fig.savefig(raiz / "Figuras/caudas.pdf"); plt.close()
