"""Gera as figuras e os números das tabelas do capítulo 4."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from imagens_rotacao import imagens_rotacao
from distancias import distancias
from grafo import grafo
from pca_nucleo import pca_nucleo
from isomap import isomap
from laplaciano import laplaciano
from lle import matriz_lle, menores
from ltsa import matriz_ltsa
from pca_grafo import pca_grafo
from rolo_suico import rolo_suico

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]

# os dados do capítulo 1, com o mesmo sorteio, e o rolo suíço
rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
limpas = imagens_rotacao(ang)
imagens = limpas + 0.01 * rng.normal(size=limpas.shape)
arq = np.load(raiz / "Codigos/dados/digitos.npz")
digitos, classe = arq["X"].astype(float), arq["y"]
rolo, t, y = rolo_suico(2000, np.random.default_rng(2))
q, n = imagens.shape
rng = np.random.default_rng(7)


def moldura(a):
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


partes = sys.argv[1:] or ["rolo", "escala", "aneis", "densidade", "algarismos", "imagens"]


def pesos(D, K):
    W = np.isfinite(grafo(D, K)) * 1.0
    np.fill_diagonal(W, 0)
    return W


def lap(W):
    return np.diag(W.sum(1)) - W


def ajuste(Z, C):
    """Fração da variância de cada coluna de C explicada por uma função afim de Z."""
    A = np.c_[np.ones(len(Z)), Z]
    E = C - A @ np.linalg.lstsq(A, C, rcond=None)[0]
    return 1 - np.sum(E**2, 0) / np.sum((C - C.mean(0))**2, 0)


def erro_angulo(Z, ang):
    """Erro médio do ângulo lido, em graus, com a melhor origem e o melhor sentido."""
    th = np.arctan2(Z[:, 1], Z[:, 0]); e = []
    for sentido in (1, -1):
        d = np.exp(1j * (sentido * th - ang))
        e.append(np.degrees(np.mean(np.abs(np.angle(d / np.mean(d))))))
    return min(e)


def acerto(Z):
    E = distancias(Z); np.fill_diagonal(E, np.inf)
    return np.mean(classe[E.argmin(1)] == classe)


if "rolo" in partes or "escala" in partes:
    D = distancias(rolo)
    s = 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)); s -= 0.5 * (1.5 * np.pi * np.sqrt(1 + 2.25 * np.pi**2) + np.arcsinh(1.5 * np.pi))
    C = np.c_[s, y]; print("folha: comprimento %.1f, altura 20" % s.max())

if "escala" in partes:
    for K in (6, 10, 20, 30, 40, 60):
        W = pesos(D, K); i, j = np.nonzero(np.triu(W))
        Zs = isomap(D, K, 2)[0], menores(matriz_lle(rolo, D, K), 2)[0], menores(matriz_ltsa(rolo, D, K, 2), 2)[0]
        E = laplaciano(W, 8)[0]
        print("escala K=%d: %d arestas, %d atalhos; pior ajuste isomap, lle, ltsa, laplaciano com 2 e 8:" % (K, len(i), np.sum(np.abs(t[i] - t[j]) > np.pi)),
              np.round([ajuste(Z, C).min() for Z in (*Zs, E[:, :2], E)], 3))

if "rolo" in partes:
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
    for a, K in zip(ax, (10, 60)):
        i, j = np.nonzero(np.triu(pesos(D, K))); ruim = np.abs(t[i] - t[j]) > np.pi
        print("grafo K=%d: arestas %d, atalhos %d, maior aresta %.2f" % (K, len(i), ruim.sum(), D[i, j].max()))
        k = np.flatnonzero(~ruim)[::max(1, len(i) // 6000)]
        for cor, w, l in (("0.65", k, 0.3), (cores[1], np.flatnonzero(ruim), 0.6)):
            a.plot(np.c_[rolo[i[w], 0], rolo[j[w], 0]].T, np.c_[rolo[i[w], 2], rolo[j[w], 2]].T, color=cor, lw=l, zorder=1 if l < 0.5 else 3)
        a.scatter(rolo[:, 0], rolo[:, 2], c=t, s=2, cmap="viridis", lw=0, zorder=2)
        a.set(aspect="equal"); a.set_title("$K=%d$" % K, fontsize=9); moldura(a)
    fig.savefig(raiz / "Figuras/grafo_rolo.pdf")
    fig, ax = plt.subplots(2, 4, figsize=(4.8, 2.7), layout="constrained")
    for linha, K in zip(ax, (10, 60)):
        Zs = {"Isomap": isomap(D, K, 2)[0], "LLE": menores(matriz_lle(rolo, D, K), 2)[0],
              "laplaciano": laplaciano(pesos(D, K), 2)[0], "LTSA": menores(matriz_ltsa(rolo, D, K, 2), 2)[0]}
        for a, (nome, Z) in zip(linha, Zs.items()):
            print("rolo K=%d %s ajuste (s, y) = %.3f %.3f" % (K, nome, *ajuste(Z, C)))
            a.scatter(*Z.T, c=t, s=1.2, cmap="viridis", lw=0); moldura(a)
            if K == 10: a.set_title(nome, fontsize=9)
        linha[0].set_ylabel("$K=%d$" % K)
    fig.savefig(raiz / "Figuras/desenrolar.pdf")
    Z, lam = laplaciano(pesos(D, 10), 8)
    print("1-lambda do rolo", np.round((1 - lam) * 1e4, 1), "ajuste com 8:", np.round(ajuste(Z, C), 3), "y só com o 5o:", np.round([ajuste(Z[:, [k]], C)[1] for k in range(8)], 2))
    fig, ax = plt.subplots(3, 1, figsize=(4.6, 2.6), layout="constrained", sharex=True)
    for a, k in zip(ax, (0, 1, 4)):
        a.scatter(s, y, c=Z[:, k], s=3, cmap="RdBu_r", lw=0); a.set(aspect="equal", yticks=[0, 20], ylabel=r"$\psi_{%d}$" % (k + 2))
    ax[-1].set_xlabel("comprimento ao longo da espiral")
    fig.savefig(raiz / "Figuras/autovetores_folha.pdf")
    for e in (1, 3, 10, 30):
        print("núcleo gaussiano s=%d no rolo" % e, np.round(ajuste(pca_nucleo(np.exp(-D**2 / (2 * e**2)), 2)[0], C), 2))

if "aneis" in partes:
    g = rng.uniform(0, 2 * np.pi, 400); r = np.r_[np.full(200, 1.0), np.full(200, 3.0)] + 0.12 * rng.normal(size=400)
    P = np.c_[r * np.cos(g), r * np.sin(g)]; D = distancias(P)
    Z, mu = pca_nucleo(np.exp(-D**2 / 2), 6)
    f = [abs(np.corrcoef(Z[:, k], np.arange(400) < 200)[0, 1]) for k in range(6)]
    print("anéis: correlação de cada componente com o anel", np.round(f, 2))
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.2), layout="constrained")
    for w, cor in ((slice(0, 200), cores[0]), (slice(200, 400), cores[1])):
        ax[0].plot(*P[w].T, "o", ms=2, color=cor, mew=0); ax[1].plot(Z[w, 0], Z[w, 1], "o", ms=2, color=cor, mew=0)
    ax[0].set(aspect="equal"); ax[0].set_title("dados", fontsize=9); ax[1].set_title("PCA com núcleo", fontsize=9)
    ax[1].set(xlabel="coordenada 1", ylabel="coordenada 2")
    moldura(ax[0]); ax[1].set(xticks=[], yticks=[])
    fig.savefig(raiz / "Figuras/aneis.pdf")

if "densidade" in partes:
    g = np.random.default_rng(3); th = g.uniform(0, 2 * np.pi, 20000)
    th = np.sort(th[g.uniform(size=20000) < (1 + 0.9 * np.cos(th)) / 1.9][:2000])
    P = np.c_[np.cos(th), np.sin(th)]; W = np.exp(-distancias(P)**2 / (2 * 0.15**2))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75), layout="constrained")
    ax[0].plot(*(P * (1 + 0.03 * g.normal(size=2000))[:, None]).T, "o", ms=0.9, color=cores[0], mew=0)
    ax[0].set_title("dados", fontsize=9)
    for a, alfa in zip(ax[1:], (0, 1)):
        Z, lam = laplaciano(W, 2, alfa); Z = Z / np.sqrt(np.mean(Z**2, 0)); R = np.hypot(*Z.T)
        print("densidade alfa=%d: erro do ângulo %.2f graus, raio de %.2f a %.2f" % (alfa, erro_angulo(Z, th), R.min(), R.max()))
        a.plot(*Z.T, "o", ms=0.9, color=cores[0], mew=0); a.set_title(r"$\alpha=%d$" % alfa, fontsize=9)
    for a in ax: a.set(aspect="equal"); moldura(a)
    fig.savefig(raiz / "Figuras/densidade.pdf")

if "algarismos" in partes:
    D = distancias(digitos); A = digitos - digitos.mean(0); m1 = np.linalg.norm(A, 2)**2
    L = lap(pesos(D, 10)); T = sum(lap(pesos(D, k)) / k for k in range(1, 11)); Zs = {}
    for nome, H in (("um grafo", L), ("dez escalas", T)):
        lm = np.linalg.eigvalsh(H)[-1]
        for b in (0, 0.5, 0.8, 0.95, 0.99):
            Q, mu = pca_grafo(A, H, b / (1 - b) * m1 / lm, 10); Zs[nome, b] = Q
            print("algarismos", nome, "beta=%.2f" % b, "acerto d=2,3,5,10:", np.round([acerto(Q[:, :d]) for d in (2, 3, 5, 10)], 3))
    B = laplaciano(pesos(D, 10), 10)[0]; print("algarismos laplaciano", np.round([acerto(B[:, :d]) for d in (2, 3, 5, 10)], 3))
    B = isomap(D, 10, 10)[0]; print("algarismos isomap", np.round([acerto(B[:, :d]) for d in (2, 3, 5, 10)], 3))
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.8), layout="constrained")
    for a, b in zip(ax, (0, 0.8, 0.99)):
        Q = Zs["um grafo", b]; a.scatter(Q[:, 0], Q[:, 1], c=classe, cmap="tab10", s=1.5, lw=0)
        for k in range(10): a.text(*np.median(Q[classe == k, :2], 0), str(k), fontsize=8, weight="bold", ha="center", va="center")
        a.set_title(r"$\beta=%s$" % str(b).replace(".", "{,}"), fontsize=9); moldura(a)
    fig.savefig(raiz / "Figuras/pca_grafo.pdf")

if "imagens" in partes:
    e = np.random.default_rng(5).normal(size=limpas.shape)
    for sg, X in ((0.01, imagens), (0.1, limpas + 0.1 * e), (0.3, limpas + 0.3 * e)):
        D = distancias(X); K = 20; A = X - X.mean(0); W = pesos(D, K); U = np.linalg.svd(A, full_matrices=False)[0]
        print("imagens s=%.2f K=%d: pca %.2f isomap %.2f laplaciano %.2f lle %.2f ltsa %.2f" % (sg, K, erro_angulo(U, ang),
            erro_angulo(isomap(D, K, 2)[0], ang), erro_angulo(laplaciano(W, 2)[0], ang), erro_angulo(menores(matriz_lle(X, D, K), 2)[0], ang),
            erro_angulo(menores(matriz_ltsa(X, D, K, 1), 2)[0], ang)))
    D = distancias(imagens); print("isomap das imagens, mu/|mu|:", np.round(isomap(D, 20, 2)[2][:6] / np.abs(isomap(D, 20, 2)[2]).sum(), 3))
