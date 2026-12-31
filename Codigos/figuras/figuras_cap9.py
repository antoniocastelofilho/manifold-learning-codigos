"""Gera as figuras e os números das tabelas do capítulo 9.

Partes, na linha de comando: ciclos, malhas, pentagono, orientacao, rips, diagramas, laplaciano, exercicios.
As partes diagramas e exercicios usam o pacote ripser; as outras, só NumPy, SciPy e Matplotlib."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from alinha import alinha
from codimensao import monta, sobrepostos, gira, F, leva, secao
from homologia import reduz, betti, rips
from malha import Malha, euler, bordo, triangulos, recorta
from topologia import faces, espalha, fecha, betti_real, quadrado, laplaciano_persistente

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
partes = sys.argv[1:] or ["ciclos", "malhas", "pentagono", "orientacao", "rips", "diagramas", "laplaciano", "exercicios"]
dois = 2 * np.pi


def rolo(q=12000, sg=0.008, s=3):
    r = np.random.default_rng(s); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q)
    return np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + sg * r.normal(size=(q, 3))


def toro(q, r):
    t = r.uniform(0, dois, (q, 2))
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])]


def klein(q, r):
    u, w = r.uniform(0, dois, (2, q))
    return np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)


def circulo(q=80, sg=0.05):
    r = np.random.default_rng(1); a = r.uniform(0, dois, q)
    return np.c_[np.cos(a), np.sin(a)] + sg * r.normal(size=(q, 2))


def elos(x):
    a, b, c = x[:, :2], x[:, 2:4], x[:, 4:]; n = lambda z: np.sum(z * z, 1) - 1
    return np.stack([n(a - [1, 0]), n(b - a), n(c - b), n(c)], 1)


def pentagono(a, b, s):
    """Configuração com as barras 2 e 3 nos ângulos a e b."""
    p2 = np.array([1 + np.cos(a), np.sin(a)]); p3 = p2 + [np.cos(b), np.sin(b)]; r = np.hypot(*p3)
    return np.r_[p2, p3, p3 / 2 + s * np.sqrt(1 - r**2 / 4) * np.array([-p3[1], p3[0]]) / r]


def dist_elos(X):
    Y = X.copy()
    for _ in range(15):
        a, b, c = Y[:, :2], Y[:, 2:4], Y[:, 4:]; J = np.zeros((len(Y), 4, 6)); J[:, 0, :2] = a - [1, 0]; J[:, 1, :2] = a - b; J[:, 1, 2:4] = b - a; J[:, 2, 2:4] = b - c; J[:, 2, 4:] = c - b; J[:, 3, 4:] = c; J *= 2
        Y -= np.einsum("eji,ej->ei", J, np.linalg.solve(J @ J.transpose(0, 2, 1), elos(Y)[:, :, None])[:, :, 0])
    return np.linalg.norm(X - Y, axis=1)


def superficie(ax, T, cor, vista):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; c = np.array(matplotlib.colors.to_rgb(cor)) * (0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.35, 0.82])))[:, None]
    ax.add_collection3d(Poly3DCollection(T, facecolors=np.c_[c, np.full(len(c), 0.55)], linewidths=0, rasterized=True)); q = T.reshape(-1, 3); b, e = q.min(0), q.max(0); ax.set(xlim=(b[0], e[0]), ylim=(b[1], e[1]), zlim=(b[2], e[2])); ax.set_box_aspect(e - b, zoom=1.3); ax.view_init(*vista); ax.set_axis_off()


if "ciclos" in partes:
    # um anel triangulado: dois laços em volta do buraco e um que é bordo
    N = 12; P = np.array([[(1 + 0.6 * j) * np.cos(dois * (i + j / 2) / N), (1 + 0.6 * j) * np.sin(dois * (i + j / 2) / N)] for j in range(3) for i in range(N)]); v = lambda i, j: j * N + i % N
    T = [t for j in range(2) for i in range(N) for t in ((v(i, j), v(i + 1, j), v(i, j + 1)), (v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)))]; S = fecha(T); n = {s: a for a, s in enumerate(sum(S, []))}
    print("anel: %s, Betti %s, reais %s" % ([len(s) for s in S], betti([[n[s[:i] + s[i + 1:]] for i in range(len(s))] if len(s) > 1 else [] for s in n], [len(s) - 1 for s in n]), betti_real(S)))
    fig, a = plt.subplots(figsize=(2.5, 2.5)); a.triplot(*P.T, T, c="0.75", lw=0.5)
    regiao = [T[2 * 0], T[1], T[2 * N], T[2 * N + 1], T[2]]; conta = {}
    for t in regiao:
        a.fill(*P[list(t)].T, color="#dbe9f4", lw=0)
        for e in ((0, 1), (0, 2), (1, 2)):
            k = tuple(sorted((t[e[0]], t[e[1]]))); conta[k] = conta.get(k, 0) + 1
    for k, c in conta.items():
        if c == 1:
            a.plot(*P[list(k)].T, c=cores[0], lw=2)
    a.plot(*P[[v(i, 0) for i in range(N + 1)]].T, c=cores[1], lw=2)
    fora = [v(i, 2) for i in range(3, 9)] + [v(i, 1) for i in range(9, N + 4)] + [v(3, 2)]
    a.plot(*P[fora].T, c=cores[2], lw=2, ls="--"); print("arestas do laço de fora:", all(tuple(sorted(e)) in n for e in zip(fora, fora[1:])))
    a.set_aspect("equal"); a.axis("off"); fig.savefig(raiz / "Figuras/ciclos.pdf"); plt.close()

if "malhas" in partes:
    def conta(nome, C):
        t = time.time(); b = betti(*faces(C)); print("%s: %s, V-E+F...=%d, defeitos %s, Betti %s, %.1f s" % (nome, C["num"], euler(C), bordo(C), b, time.time() - t), flush=True)
    anda = lambda f, n, k, h, p: Malha(f, n, k, h).percorre(np.array([p], float))
    conta("esfera", anda(lambda x: np.sum(x**2, 1, keepdims=True) - 1, 3, 1, 0.2, [1, 0, 0]))
    conta("toro", anda(lambda x: np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36], 1), 4, 2, 0.2, [1, 0, 0.6, 0]))
    conta("dois furos", anda(lambda x: ((x[:, 0]**2 * (1 - x[:, 0]**2) - x[:, 1]**2)**2 + x[:, 2]**2 - 0.01)[:, None], 3, 1, 0.05, [1.05, 0, 0]))
    conta("esfera x círculo", anda(lambda x: ((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + x[:, 3]**2 - 0.36)[:, None], 4, 1, 0.35, [1.6, 0, 0, 0]))
    X = rolo(); P = monta(X, 2, 0.15); P = gira(P, alinha(P["N"], sobrepostos(P)[1])); z, s = leva(P, X[:20]); C = Malha(lambda x: F(P, x), 3, 1, 0.075).percorre(z[s < 1e-6][:3]); conta("rolo", recorta(C, cKDTree(X).query(C["P"])[0] < 0.05))
    r = np.random.default_rng(2); u, w = r.uniform(0, dois, 20000), r.uniform(-0.4, 0.4, 20000); X = np.stack([(1 + w * np.cos(u / 2)) * np.cos(u), (1 + w * np.cos(u / 2)) * np.sin(u), w * np.sin(u / 2)], 1)
    P = monta(X, 2, 0.2); z, s = leva(P, X[:20]); C = Malha(lambda x: secao(P, x, True), 3, 1, 0.07, True).percorre(z[s < 1e-6][:3]); conta("Möbius", recorta(C, cKDTree(X).query(C["P"])[0] < 0.05))

if "pentagono" in partes:
    for h in (0.4, 0.3, 0.2):
        C = Malha(elos, 6, 4, h).percorre(pentagono(1.2, 2.5, 1)[None]); d = dist_elos(C["P"]); print("pentágono, h=%g: %s, V-E+F=%d, defeitos %s, erro %.4f, Betti %s" % (h, C["num"], euler(C), bordo(C), np.sqrt(np.mean(d**2)), betti(*faces(C))), flush=True)
        G = C if h == 0.4 else G
    fig = plt.figure(figsize=(4.8, 2.2)); a = fig.add_axes([0, 0.05, 0.42, 0.9])
    for i, (u, w, s) in enumerate(((1.2566, 2.5133, 1), (0.6, 2.9, 1), (2.6, 0.9, 1), (1.0, 3.6, -1), (-0.5, 1.9, 1), (2.2, 4.4, 1))):
        p = pentagono(u, w, s); q = np.r_[0, 0, 1, 0, p, 0, 0].reshape(-1, 2) + [3.0 * (i % 3), -2.6 * (i // 3)]; a.plot(*q.T, "-o", c=cores[0], ms=2.5, lw=1.1); a.plot(*q[:2].T, c="k", lw=2.2)
    a.set_aspect("equal"); a.axis("off"); b = fig.add_axes([0.42, 0, 0.58, 1], projection="3d"); m = G["P"].mean(0); V = np.linalg.svd(G["P"] - m, full_matrices=False)[2]; superficie(b, (triangulos(G)[0] - m) @ V[:3].T, "#7fb2d9", (28, -60)); fig.savefig(raiz / "Figuras/pentagono.pdf"); plt.close()

if "orientacao" in partes:
    for nome, vira in (("toro", False), ("Klein", True)):
        S = fecha(quadrado(8, 8, vira)); n = {s: a for a, s in enumerate(sum(S, []))}; print(nome, [len(s) for s in S], "módulo 2:", betti([[n[s[:i] + s[i + 1:]] for i in range(len(s))] if len(s) > 1 else [] for s in n], [len(s) - 1 for s in n]), "reais:", betti_real(S))

if "rips" in partes:
    X = circulo(36, 0.06); D = cdist(X, X); fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75))
    G, e, dim = rips(D, 2.5); par, solta = reduz(G); L = sorted([(e[j] - e[i], e[i], e[j]) for i, j in par.items() if dim[i] == 1], reverse=True)[:2]; print("36 pontos: laços mais longos", np.round(L, 2).tolist(), "junta tudo em %.2f" % max(e[j] for i, j in par.items() if dim[i] == 0))
    for a, s in zip(ax, (0.3, 0.8, 1.8)):
        H, _, dim = rips(D, s); b = betti(H, dim); print("escala %g: Betti %s, células %s" % (s, b[:2], np.bincount(dim)))
        for i in range(36):
            for j in range(i):
                if D[i, j] <= s:
                    a.plot(*X[[i, j]].T, c=cores[0], lw=0.4, alpha=0.7)
                    [a.fill(*X[[i, j, k]].T, color="#a9cbe6", lw=0, zorder=0) for k in range(j) if D[i, k] <= s and D[j, k] <= s]
        a.plot(*X.T, ".", c="k", ms=3); a.set_aspect("equal"); a.axis("off"); a.set_title("$r=%s$" % str(s).replace(".", "{,}"), fontsize=9)
    fig.savefig(raiz / "Figuras/rips.pdf"); plt.close()
    X = circulo(); t = time.time(); G, e, dim = rips(cdist(X, X), 2.0); par, _ = reduz(G); print("80 pontos: %d células, %.1f s, laço mais longo" % (len(G), time.time() - t), max((e[j] - e[i], e[i], e[j]) for i, j in par.items() if dim[i] == 1))

if "diagramas" in partes:
    from ripser import ripser
    from imagens_rotacao import imagens_rotacao
    def barras(nome, X, j=3, **k):
        t = time.time(); D = ripser(X, **k)["dgms"]; print("%s, %.1f s" % (nome, time.time() - t))
        for i, d in enumerate(D):
            print("   dimensão %d:" % i, np.round(d[np.argsort(d[:, 0] - d[:, 1])][:j], 2).tolist())
        return D
    r = np.random.default_rng(1); T = toro(20000, r) + 0.02 * r.normal(size=(20000, 4)); i, e = espalha(T, 350, r); print("cobertura %.3f" % e); A = barras("toro", T[i], maxdim=2, thresh=1.9)
    R = rolo(); i, e = espalha(R, 800, r); print("cobertura %.3f" % e); B = barras("rolo", R[i], maxdim=1)
    K = klein(20000, r); i, e = espalha(K, 400, r); print("cobertura %.3f" % e); [barras("Klein, módulo %d" % c, K[i], maxdim=2, thresh=1.0, coeff=c) for c in (2, 3)]
    X = circulo(); C = barras("círculo", X); barras("círculo e um ponto no centro", np.r_[X, [[0, 0]]])
    X = imagens_rotacao(np.sort(r.uniform(0, dois, 120))); D = cdist(X, X); print("imagens: maior distância %.1f" % D.max()); barras("120 imagens", D, distance_matrix=True); barras("120 imagens com ruído 0,2", X + 0.2 * r.normal(size=X.shape))
    fig, ax = plt.subplots(1, 3, figsize=(5.0, 1.9))
    for a, D, nome, M in zip(ax, (C, A, B), ("círculo", "toro de $\\mathbb{R}^4$", "rolo suíço"), (2.0, 1.9, 0.9)):
        a.plot([0, M], [0, M], c="0.6", lw=0.6); a.axhline(M * 1.04, c="0.6", lw=0.6, ls="--")
        for j, d in enumerate(D):
            a.plot(d[:, 0], np.where(np.isinf(d[:, 1]), M * 1.04, d[:, 1]), "o^s"[j], ms=[2.5, 3.5, 3][j], c=cores[j], mec="none", alpha=0.8, label="dimensão %d" % j, clip_on=False)
        a.set(title=nome, xlabel="nasce", xlim=(-0.02 * M, M), ylim=(0, M * 1.08), aspect="equal"); a.title.set_fontsize(9); a.xaxis.set_major_locator(plt.MaxNLocator(3)); a.yaxis.set_major_locator(plt.MaxNLocator(3)); a.xaxis.set_major_formatter(lambda x, _: ("%g" % round(x, 2)).replace(".", ",")); a.yaxis.set_major_formatter(lambda x, _: ("%g" % round(x, 2)).replace(".", ","))
    ax[0].set_ylabel("morre"); ax[1].legend(fontsize=6.5, loc="lower right", handletextpad=0.1); fig.tight_layout(w_pad=0.8); fig.savefig(raiz / "Figuras/diagramas.pdf"); plt.close()

if "laplaciano" in partes:
    t = dois * np.arange(24) / 24; X = np.c_[np.cos(t), np.sin(t)] + 0.05 * np.random.default_rng(5).normal(size=(24, 2)); D = cdist(X, X)
    def ate(s):
        S = [[(i,) for i in range(24)], [(i, j) for i in range(24) for j in range(i + 1, 24) if D[i, j] <= s]]; E = set(S[1]); return S + [[(i, j, k) for i, j in S[1] for k in range(j + 1, 24) if (i, k) in E and (j, k) in E]]
    G, e, dim = rips(D, 2.5); par, solta = reduz(G); inf = float("inf"); morte = {i: e[par[i]] if i in par else inf for i in list(par) + list(solta)}
    for a, b in ((0.2, 0.2), (0.2, 0.5), (0.5, 0.5), (0.5, 1.2), (0.5, 1.9)):
        Sa, Sb = ate(a), ate(b); z = []
        for j in (0, 1):
            w = np.linalg.eigvalsh(laplaciano_persistente(Sa, Sb, j)); z.append((int(np.sum(w < 1e-8)), sum(1 for i in morte if dim[i] == j and e[i] <= a and morte[i] > b), round(w[w > 1e-8].min(), 3)))
        print("escalas %g e %g: (núcleo, barras, menor autovalor positivo) %s" % (a, b, z))

if "exercicios" in partes:
    from ripser import ripser
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    # hexágono regular
    t = dois * np.arange(6) / 6; X = np.c_[np.cos(t), np.sin(t)]; print("hexágono:", [np.round(d, 3).tolist() for d in ripser(X, maxdim=2)["dgms"]])
    # rolo suíço com as distâncias no grafo de 8 vizinhos
    R = rolo(); X = R[espalha(R, 800, np.random.default_rng(1))[0]]; d, j = cKDTree(X).query(X, 9); D = shortest_path(coo_matrix((d[:, 1:].ravel(), (np.repeat(np.arange(800), 8), j[:, 1:].ravel())), shape=(800, 800)), directed=False)
    for nome, A in (("em R^3", cdist(X, X)), ("no grafo", D)):
        g = ripser(A, distance_matrix=True)["dgms"][1]; print("rolo, distâncias %s: maior %.2f, laços mais longos" % (nome, A.max()), np.round(g[np.argsort(g[:, 0] - g[:, 1])][:3], 2).tolist())
    # pentágono com a barra fixa de comprimento c
    for c in (0.5, 1.5, 2.5):
        def f(x):
            y = elos(x); y[:, 0] = np.sum((x[:, :2] - [c, 0])**2, 1) - 1; return y
        for b in np.linspace(0, dois, 200):
            p2 = np.array([c - np.cos(0.3), np.sin(0.3)]); p3 = p2 + [np.cos(b), np.sin(b)]; r = np.hypot(*p3)
            if 0.3 < r < 1.8:
                break
        p = np.r_[p2, p3, p3 / 2 + np.sqrt(1 - r**2 / 4) * np.array([-p3[1], p3[0]]) / r]; C = Malha(f, 6, 4, 0.3).percorre(p[None]); print("barra fixa %g: %s, V-E+F=%d, defeitos %s, Betti %s" % (c, C["num"], euler(C), bordo(C), betti(*faces(C))), flush=True)
