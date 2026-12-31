"""Repete com vários sorteios experimentos que, nos capítulos 4, 7 e 8, usam um só.

Partes, na linha de comando: janela, metades, imagens, toros. Cada parte pede poucos minutos por processador."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
import codimensao as cd
from malha import Malha, euler, bordo, componentes, triangulos, projeta
from paralelo import monta_lote
partes = sys.argv[1:] or ["janela", "metades", "imagens", "toros"]
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
dois = 2 * np.pi


def toro(q, sg, r):
    t = r.uniform(0, dois, (q, 2))
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])] + sg * r.normal(size=(q, 4))


def esfera(q, sg, r):
    x = r.normal(size=(q, 3))
    return x / np.linalg.norm(x, axis=1)[:, None] + sg * r.normal(size=(q, 3))


dist = {"toro": lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1]) - 1, np.hypot(x[:, 2], x[:, 3]) - 0.6), "esfera": lambda x: np.linalg.norm(x, axis=1) - 1}
gera, chi = {"toro": toro, "esfera": esfera}, {"toro": 0, "esfera": 2}


def reconstroi(X, h):
    n = X.shape[1]
    P = monta_lote(X, 2, h)
    E = cd.sobrepostos(P)[0]
    P = cd.gira(P, cd.sincroniza(P, E)[0])
    y, r = cd.leva(P, X[:20])
    return P, E, Malha(lambda x: cd.F(P, x), n, n - 2, h / 2).percorre(y[r < 1e-6][:3])


def forma(C, nome):
    return bool(euler(C) == chi[nome] and bordo(C) == (0, 0) and componentes(C) == 1)


def um(a):
    nome, q, sg, c, s = a
    try:
        C = reconstroi(gera[nome](q, sg, np.random.default_rng(100 + s)), c * sg)[2]
        return a, forma(C, nome), rms(dist[nome](C["P"]))
    except Exception:
        return a, False, np.nan


def metades(s):
    r = np.random.default_rng(200 + s)
    X = toro(20000, 0.02, r)
    h, L = 0.2, []
    for Y in (X[::2], X[1::2], X):
        P, E, C = reconstroi(Y, h)
        L.append((P, E, C))
    A, B, T = (l[2]["P"] for l in L)
    P, E = L[2][:2]
    viz = X[cKDTree(X).query(X[:2000], 30)[1]]
    viz = viz - viz.mean(1, keepdims=True)
    v = np.linalg.eigvalsh(np.einsum("ena,enb->eab", viz, viz) / 29)
    entre = rms(np.linalg.norm(projeta(A, triangulos(L[1][2])[0])[0] - A, axis=1))
    return [forma(l[2], "toro") for l in L] + [entre, rms(dist["toro"](A)), rms(dist["toro"](T)), np.sqrt(np.mean(v[:, :2])), cd.concordancia(P, E).min()]


def imagem(a):
    from distancias import distancias
    from grafo import grafo
    from imagens_rotacao import imagens_rotacao
    from isomap import isomap
    from laplaciano import laplaciano
    from lle import matriz_lle, menores
    from ltsa import matriz_ltsa
    sg, s = a
    r = np.random.default_rng(400 + s)
    ang = np.sort(r.uniform(0, dois, 720))
    X = imagens_rotacao(ang)
    X = X + sg * r.normal(size=X.shape)
    D = distancias(X)
    W = np.isfinite(grafo(D, 20)) * 1.0
    np.fill_diagonal(W, 0)

    def erro(Z):
        t = np.arctan2(Z[:, 1], Z[:, 0]); e = []
        for v in (1, -1):
            d = np.exp(1j * (v * t - ang)); e.append(np.degrees(np.mean(np.abs(np.angle(d / d.mean())))))
        return min(e)
    return [erro(Z) for Z in (np.linalg.svd(X - X.mean(0), full_matrices=False)[0], isomap(D, 20, 2)[0], menores(matriz_lle(X, D, 20), 2)[0], laplaciano(W, 2)[0], menores(matriz_ltsa(X, D, 20, 1), 2)[0])]


def produto(a):
    from alinha import alinha
    m, h, s = a
    c = lambda t: np.stack([np.cos(t), np.sin(t)], 2).reshape(len(t), -1)
    r = np.random.default_rng(500 + s)
    q = 20000 if m == 2 else 40000
    P = cd.monta(c(r.uniform(0, dois, (q, m))) + 0.03 * r.normal(size=(q, 2 * m)), m, h)
    E, V = cd.sobrepostos(P)
    P = cd.gira(P, alinha(P["N"], V))
    z, e = cd.leva(P, c(r.uniform(0, dois, (500, m))))
    z = z[e < 1e-6].reshape(-1, m, 2)
    return a, 1000 * rms(np.linalg.norm(np.linalg.norm(z, axis=2) - 1, axis=1))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        if "janela" in partes:
            casos = [("toro", 20000, 0.08), ("toro", 5000, 0.08), ("esfera", 10000, 0.08), ("esfera", 2500, 0.08), ("toro", 20000, 0.04)]
            for n, q, sg in casos:
                R = list(ex.map(um, [(n, q, sg, c, s) for c in (2, 2.5, 3, 3.5, 4) for s in range(10)]))
                print(n, q, sg, [(c, sum(b for a, b, _ in R if a[3] == c), round(float(np.nanmedian([e for a, _, e in R if a[3] == c])), 4)) for c in (2, 2.5, 3, 3.5, 4)], flush=True)
        if "metades" in partes:
            R = np.array(list(ex.map(metades, range(10))))
            print("formas certas (metade, metade, todos):", R[:, :3].sum(0), "\nentre metades, metade ao toro, todos ao toro, sigma estimado, menor concordância:", R[:, 3:].mean(0).round(4), "\nmínimo", R[:, 3:].min(0).round(4), "\nmáximo", R[:, 3:].max(0).round(4))
        if "imagens" in partes:
            for sg in (0.01, 0.1, 0.3):
                R = np.array(list(ex.map(imagem, [(sg, s) for s in range(10)])))
                print("imagens", sg, "PCA, Isomap, LLE, laplaciano, LTSA: média", R.mean(0).round(2), "desvio", R.std(0, ddof=1).round(2), flush=True)
        if "toros" in partes:
            for m, hs in ((2, (0.8, 0.4, 0.2)), (3, (0.8, 0.6, 0.4))):
                R = np.array([b for _, b in ex.map(produto, [(m, h, s) for h in hs for s in range(10)])]).reshape(3, 10)
                print("produto de %d circunferências, ruído 0,03, h=%s: média" % (m, hs), R.mean(1).round(1), "desvio", R.std(1, ddof=1).round(2), flush=True)
