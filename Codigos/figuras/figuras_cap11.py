"""Gera as figuras e os números das tabelas do capítulo 11.

Partes, na linha de comando: custo, pca, lotes, rede (três minutos, quase todos na malha de R^6), livre, auto, s2s2, fch, exercicios.
Usa NumPy, SciPy, Matplotlib e, na parte s2s2, Numba. Os tempos dependem do computador."""
from math import gamma
from pathlib import Path
from time import time
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
import codimensao as cd
from alinha import alinha
from corrige import corrige
from malha import Malha, euler, bordo, componentes, triangulos
from paralelo import monta_lote, alinha_niveis, F_blocos
from rede import cria, treina, avalia_rede

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
partes = sys.argv[1:] or ["custo", "pca", "lotes", "rede", "livre", "auto", "s2s2", "fch", "exercicios"]
dois = 2 * np.pi
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
suportes = lambda n: np.pi**(n / 2) / gamma(n / 2 + 1) * (0.75 * np.sqrt(n))**n


def salva(nome):
    plt.savefig(raiz / "Figuras" / f"{nome}.pdf")
    plt.close()


def esfera(g, q):
    v = g.normal(size=(q, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def sincroniza(P):
    E, _ = cd.sobrepostos(P)
    P = cd.gira(P, cd.sincroniza(P, E)[0])
    c = cd.concordancia(P, cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray"))
    return P, c


if "custo" in partes:
    g, med = np.random.default_rng(0), []
    Y = esfera(g, 20000)
    for n in range(3, 9):
        Q = np.linalg.qr(g.normal(size=(n, n)))[0]
        X = Y @ Q[:, :3].T + 0.01 * g.normal(size=(20000, n))
        P = cd.monta(X, 2, 0.2)
        i = cd.pares(P, X[:4000])[0]
        t = time(); cd.secao(P, X[:4000]); t = time() - t
        med.append(len(i) / 4000)
        print(n, "3^n", 3**n, "média da caixa cheia %.1f" % suportes(n), "suportes", len(P["c"]), "por ponto %.1f" % med[-1], "%.0f us por valor" % (t / 4e-3), flush=True)
        if n <= 6:
            P, _ = sincroniza(P)
            z = cd.leva(P, X[:10])[0][:3]
            M = Malha(lambda x: cd.F(P, x), n, n - 2, 0.1)
            t = time(); C = M.percorre(z)
            print("   malha", C["num"], "chi", euler(C), bordo(C), "testados", M.testados, "valores de F", len(M.vk), "%.1f s" % (time() - t), flush=True)
    n = np.arange(3, 9)
    plt.figure(figsize=(3.9, 2.7))
    plt.semilogy(n, 3.0**n, "-", c="0.6", label="$3^n$")
    plt.semilogy(n, [suportes(a) for a in n], "s--", c=cores[1], ms=4, label="caixa cheia de suportes")
    plt.semilogy(n, med, "o-", c=cores[0], ms=4, label="esfera $S^2$ em $\\mathbb{R}^n$")
    plt.xlabel("$n$"); plt.ylabel("suportes por ponto"); plt.legend()
    salva("cap11_custo")

if "pca" in partes:
    g, D = np.random.default_rng(1), 30
    amp = [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]
    curva = lambda t: np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in amp]).T
    Q = np.linalg.qr(g.normal(size=(D, D)))[0][:, :10]
    q, s = 3000, 0.03
    t = g.uniform(0, dois, q)
    X = curva(t) @ Q.T + s * g.normal(size=(q, D))
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    print("variâncias", np.round(S[:12]**2 / q, 4), "total", round(np.sum(S**2) / q, 3))
    tt = np.linspace(0, dois, 1200, endpoint=False)
    G = curva(tt) @ Q.T
    dd = np.linalg.norm(G[:, None] - G[None], axis=2) + np.eye(1200)
    am = X[:1500]; da = np.linalg.norm(am[:, None] - am[None], axis=2); longe = da > 0.5
    guarda = {}
    for d in range(2, 8):
        W = Vt[:d].T
        Z, z = (X - mu) @ W, (G - mu) @ W
        c = (np.linalg.norm(z[:, None] - z[None], axis=2) / dd + np.eye(1200)).min()
        ca = (np.linalg.norm(Z[:1500, None] - Z[None, :1500], axis=2)[longe] / da[longe]).min()
        t0 = time()
        P = cd.monta(Z, 1, 0.15)
        P = cd.gira(P, alinha(P["N"], cd.sobrepostos(P)[1]))
        y, r = cd.leva(P, Z[:20])
        C = Malha(lambda x: cd.F(P, x), d, d - 1, 0.075 if d < 6 else 0.15).percorre(y[r < 1e-6][:3])
        t0 = time() - t0
        p = C["P"]
        # coordenadas perdidas: média, com reta, dos 60 dados mais próximos em R^d
        L = p @ W.T + mu
        i = cKDTree(Z).query(p, 60)[1]
        for a in range(len(p)):
            B = Z[i[a]] - Z[i[a]].mean(0)
            u = np.linalg.svd(B, full_matrices=False)[2][0]
            A = np.c_[np.ones(60), (Z[i[a]] - p[a]) @ u]
            R = X[i[a]] - mu - Z[i[a]] @ W.T
            L[a] += np.linalg.lstsq(A, R, rcond=None)[0][0]
        e = lambda y: cKDTree(G).query(y)[0]
        guarda[d] = Z, p
        print(d, "resíduo %.3f" % np.sqrt(np.sum(S[d:]**2) / q), "c %.3f" % c, "na amostra %.3f" % ca, "suportes", len(P["c"]), C["num"], bordo(C), componentes(C),
              "ruído %.3f" % rms(cKDTree(z).query(Z)[0]), "erro %.3f" % rms(e(p @ W.T + mu)), "devolvidas %.3f" % rms(e(L)), "%.1f s" % t0, flush=True)
    f, ax = plt.subplots(1, 3, figsize=(6.2, 2.1))
    for a, (i, j, tit) in zip(ax, ((0, 1, "(a) coordenadas 1 e 2"), (2, 3, "(b) coordenadas 3 e 4"), (0, 2, "(c) coordenadas 1 e 3"))):
        Z, _ = guarda[4]
        a.scatter(Z[:, i], Z[:, j], c=t, cmap="twilight", s=1.5, lw=0, rasterized=True)
        a.set_aspect("equal"); a.set_title(tit, fontsize=9); a.set_xticks([]); a.set_yticks([])
    salva("cap11_curva")

s2 = lambda g, q: (lambda a, b: np.c_[(1 + 0.45 * b[:, :1]) * a, 0.45 * b[:, 1:]])(esfera(g, q), (lambda b: b[g.uniform(size=4 * q) < ((1 + 0.45 * b[:, 0]) / 1.45)**2][:q])(esfera(g, 4 * q)))

if "lotes" in partes:
    g = np.random.default_rng(32)
    Z = s2(g, 60000) + 0.01 * g.normal(size=(60000, 5))
    t = time(); P = cd.monta(Z, 4, 0.2); t1 = time() - t
    print("um a um: suportes", len(P["c"]), "%.2f s" % t1)
    for p in (1, 2, 4):
        t = time(); L = monta_lote(Z, 4, 0.2, p, minimo=1); t2 = time() - t
        print("em bloco, processos", p, "%.2f s" % t2, flush=True)
    t = time(); L, niveis, _ = alinha_niveis(L); print("alinhamento por níveis", niveis, "%.2f s" % (time() - t))
    for p in (1, 2, 4):
        t = time(); F_blocos(L, Z, p); print("60000 valores de F, processos", p, "%.2f s" % (time() - t), flush=True)

if "rede" in partes:
    g, q = np.random.default_rng(7), 40000
    emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]
    X = emb(*g.uniform(0, dois, (2, q))) + 0.01 * g.normal(size=(q, 6))
    a = np.linspace(0, dois, 500, endpoint=False)
    G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    P = monta_lote(X, 2, 0.2)
    c = cd.concordancia(alinha_niveis(P)[0], cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray"))
    print("suportes", len(P["c"]), "alinhados por níveis: pares contrários %.4f" % np.mean(c < 0))
    P, c = sincroniza(P)
    print("sincronizados: pares contrários", np.mean(c < 0), "menor concordância %.3f" % c.min())
    f = lambda x: cd.F(P, x)
    # amostra de treino: pontos em volta dos dados, até a distância 0,33
    x = g.normal(size=(160000, 6))
    x *= (0.33 * np.sqrt(g.uniform(size=160000)) / np.linalg.norm(x, axis=1))[:, None]
    x += X[g.integers(q, size=160000)]
    y = F_blocos(P, x, 4); ok = np.isfinite(y[:, 0])
    r = cria([6, 96, 96, 4])
    t = time(); e = treina(r, x[ok], y[ok], 10000); print("treino %.0f s" % (time() - t), "erro %.4f" % e, "números na rede", sum(w.size + b.size for w, b in r))
    on = emb(*g.uniform(0, dois, (2, 20000)))
    n = lambda y: rms(np.linalg.norm(y, axis=1))
    print("|F| em M %.4f" % n(f(on)), "rede %.4f" % n(avalia_rede(r, on)))
    t = time(); f(on); a = time() - t; t = time(); [avalia_rede(r, on) for _ in range(5)]; b = (time() - t) / 5
    print("tempo por valor, em us: F %.0f, rede %.1f" % (a / 2e4 * 1e6, b / 2e4 * 1e6), flush=True)
    arv = cKDTree(X)

    def rede(x):
        y = avalia_rede(r, x).astype(float)
        y[arv.query(x, distance_upper_bound=0.33)[0] > 0.33] = np.nan
        return y

    z, s = cd.leva(P, X[:50])
    for nome, h, x0 in (("direta", f, z[s < 1e-6][:3]), ("rede", rede, corrige(lambda x: avalia_rede(r, x, True), X[:3], 5))):
        M = Malha(h, 6, 4, 0.12)
        t = time(); C = M.percorre(x0)
        print(nome, C["num"], "chi", euler(C), bordo(C), "distância %.4f" % rms(G.query(C["P"])[0]), "|F| %.4f" % n(f(C["P"][:20000])), "valores", len(M.vk), "%.0f s" % (time() - t), flush=True)
    p = C["P"][g.permutation(len(C["P"]))[:20000]]
    for j in range(1, 4):
        p = corrige(lambda x: cd.F(P, x, True), p, 1)
        print("correção", j, "distância %.4f" % rms(G.query(p)[0]), "|F| %.1e" % n(f(p)), flush=True)

if "livre" in partes:
    # a rede sem limite de distância, treinada com F alinhada só por níveis (com contradições)
    g, q = np.random.default_rng(7), 40000
    emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]
    X = emb(*g.uniform(0, dois, (2, q))) + 0.01 * g.normal(size=(q, 6))
    a = np.linspace(0, dois, 500, endpoint=False)
    G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    P = monta_lote(X, 2, 0.2)
    for nome, P1 in (("sincronizada", sincroniza(P)[0]), ("por níveis", alinha_niveis(P)[0])):
        g = np.random.default_rng(8)
        x = g.normal(size=(160000, 6))
        x *= (0.33 * np.sqrt(g.uniform(size=160000)) / np.linalg.norm(x, axis=1))[:, None]
        x += X[g.integers(q, size=160000)]
        y = F_blocos(P1, x, 4); ok = np.isfinite(y[:, 0])
        r = cria([6, 96, 96, 4]); treina(r, x[ok], y[ok], 10000)
        x0 = corrige(lambda x: avalia_rede(r, x, True), X[:50], 5)
        C = Malha(lambda x: avalia_rede(r, x).astype(float), 6, 4, 0.2).percorre(x0[:3])
        d = G.query(C["P"])[0]
        print("sem limite,", nome, C["num"], "distância %.4f" % rms(d), "máxima %.2f" % d.max(), flush=True)

if "auto" in partes:
    g = np.random.default_rng(0)
    t = np.sort(g.uniform(0, dois, 1000))
    X = np.c_[np.cos(t), np.sin(t)] + 0.01 * g.normal(size=(1000, 2))
    a = np.linspace(0, dois, 2000, endpoint=False)
    Y = np.c_[np.cos(a), np.sin(a)]
    f, ax = plt.subplots(1, 3, figsize=(6.2, 2.1))
    for d in (1, 2):
        for s in range(5):
            r = cria([2, 32, 32, d, 32, 32, 2], s)
            treina(r, X, X, 6000, 256)
            z = avalia_rede(r, Y); e = np.linalg.norm(z - Y, axis=1)
            print("código de dimensão", d, "semente", s, "erro %.4f" % rms(e), "máximo %.3f" % e.max(), "fração com erro > 0,1: %.3f" % np.mean(e > 0.1), flush=True)
            if s == 0:
                ax[d - 1].plot(*Y.T, c="0.8", lw=4); ax[d - 1].plot(*np.r_[z, z[:1]].T, c=cores[d - 1], lw=1)
                ax[d - 1].set_aspect("equal"); ax[d - 1].set_title("(%s) código em $\\mathbb{R}%s$" % ("ab"[d - 1], "" if d == 1 else "^2"), fontsize=9)
                ax[d - 1].set_xticks([]); ax[d - 1].set_yticks([])
                if d == 1:
                    ax[2].plot(a, avalia_rede(r[:3], Y)[:, 0], c=cores[0], lw=1)
                    ax[2].set_title("(c) o código de (a)", fontsize=9); ax[2].set_xlabel("ângulo"); ax[2].set_xticks([0, np.pi, dois], ["$0$", "$\\pi$", "$2\\pi$"])
    plt.tight_layout()
    salva("cap11_autocodificador")

if "s2s2" in partes:
    from cubos import vertices_perto, conta_kuhn, superficie_dual, tabela, betti_cubos
    g, q, h = np.random.default_rng(32), 150000, 0.13
    Q, b = np.linalg.qr(g.normal(size=(32, 32)))[0], g.normal(size=32)
    X = s2(g, q) @ Q[:, :5].T + b + 0.01 * g.normal(size=(q, 32))

    def dist(y):
        x = (y - b) @ Q
        d = np.sqrt((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + np.sum(x[:, 3:5]**2, 1)) - 0.45
        return np.hypot(d, np.linalg.norm(x[:, 5:], axis=1))

    t = time(); mu = X.mean(0); w, V = np.linalg.eigh(np.cov(X.T)); w, V = w[::-1], V[:, ::-1]
    print("variâncias", np.round(w[:7], 5), "%.2f s" % (time() - t))
    Z = (X - mu) @ V[:, :5]; volta = lambda z: z @ V[:, :5].T + mu
    print("distância dos dados: em R^32 %.4f, em 5 coordenadas %.4f" % (rms(dist(X)), rms(dist(volta(Z)))))
    k = cKDTree(Z).query_ball_point(Z[:2000], 0.218)
    e = np.array([np.linalg.eigvalsh(np.cov(Z[i].T))[::-1] for i in k]); print("autovalores locais / o primeiro", np.round(np.median(e / e[:, :1], axis=0), 3))
    o = h * 0.3819 * np.sqrt(np.arange(2, 7))
    for minimo in (10, 30):
        t = time(); P = monta_lote(Z, 4, h, 4, minimo=minimo); P, niveis, _ = alinha_niveis(P)
        print("mínimo", minimo, "suportes", len(P["c"]), "níveis", niveis, "%.1f s" % (time() - t), flush=True)
        t = time(); v = vertices_perto(Z, h, o); y = F_blocos(P, v * h + o, 4, estende=True)[:, 0]
        print("   vértices", len(v), "%.1f s" % (time() - t), flush=True)
        s = np.sign(y).astype(np.int8)
        t = time(); num, fora = conta_kuhn(v, s); print("   Kuhn", num, "chi", sum((-1)**j * a for j, a in enumerate(num)), "incompletos", fora, "%.1f s" % (time() - t), flush=True)
        t = time(); D = superficie_dual(v, s); r = betti_cubos(D); print("   dual", len(D), "Betti", r[0], "células", r[1], "%.1f s" % (time() - t))
        T, lo = tabela(v, s); I = -np.ones(T.shape, int); I[tuple((v - lo).T)] = np.arange(len(v)); p = []
        for a in range(5):
            i = D[D[:, a] % 2 == 0]; j = i.copy(); j[:, a] += 1; i = i.copy(); i[:, a] -= 1
            A, B = I[tuple((i.T - 1) // 2)], I[tuple((j.T - 1) // 2)]
            x = v[A] * h + o; x[:, a] += y[A] / (y[A] - y[B]) * h; p.append(x)
        e = dist(volta(np.concatenate(p))); print("   distância dos zeros nas arestas: %.4f, máxima %.4f" % (rms(e), e.max()), flush=True)
    f = plt.figure(figsize=(6.4, 2.3))
    ax = f.add_subplot(1, 3, 1)
    ax.semilogy(np.arange(1, 33), w, "o", ms=3, c=cores[0]); ax.set_xlabel("componente"); ax.set_ylabel("variância"); ax.set_title("(a) PCA em $\\mathbb{R}^{32}$", fontsize=9)
    c0 = (b - mu) @ V[:, :5]
    for j, (eixos, tit) in enumerate((((0, 1, 3), "(b) $z_3=z_5=0$"), ((0, 1, 2), "(c) $z_4=z_5=0$"))):
        def corte(x):
            z = np.tile(c0, (len(x), 1)); z[:, eixos] += x
            return cd.F(P, z)
        x = np.array([[1.45, 0, 0], [0.55, 0, 0]]) if j else np.array([[1.45, 0, 0]])
        C = Malha(corte, 3, 1, 0.1).percorre(x)
        print("corte", C["num"], euler(C), bordo(C), componentes(C))
        T, _ = triangulos(C); m = T.mean(1)
        T = T[(m[:, 1] > 0) | (m[:, 2] < 0)] if j else T
        nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-30
        luz = 0.45 + 0.55 * np.abs(nn @ np.array([0.3, -0.6, 0.74]))
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        base = np.array(matplotlib.colors.to_rgb(cores[j])); r = np.linalg.norm(T.mean(1), axis=1)
        cor = np.where((j == 1) & (r < 1), 1, 0)[:, None] * np.array(matplotlib.colors.to_rgb(cores[2])) + np.where((j == 1) & (r < 1), 0, 1)[:, None] * base
        ax = f.add_subplot(1, 3, j + 2, projection="3d")
        ax.add_collection3d(Poly3DCollection(T, facecolors=np.clip(cor * luz[:, None] + 0.15, 0, 1), edgecolors="none", rasterized=True))
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1); ax.set_box_aspect((1, 1, 1)); ax.view_init(35, -60); ax.set_axis_off(); ax.set_title(tit, fontsize=9)
    salva("cap11_s2s2")

if "fch" in partes:
    # faces de dimensão k = n - 2 que a esfera S^2 cruza, em posição qualquer: contagem direta, média exata e cota
    from itertools import combinations
    g, h = np.random.default_rng(3), 0.1
    for n in (3, 4, 5, 6, 8, 12, 20):
        conta, media = [], []
        for _ in range(20):
            Q, o = np.linalg.qr(g.normal(size=(n, n)))[0][:, :3], g.uniform(size=n) * h
            u = esfera(g, 4000)
            b = np.linalg.svd(u[:, None], full_matrices=True)[2][:, 1:]        # base tangente em cada ponto
            T = np.einsum("na,eta->ent", Q, b)
            soma, total = 0, 0
            for i, j in combinations(range(n), 2):
                soma += np.abs(T[:, i, 0] * T[:, j, 1] - T[:, i, 1] * T[:, j, 0]).mean()
                # x_i = a, x_j = b na malha: duas soluções na esfera se a distância da reta à origem é menor que 1
                A = Q[[i, j]]; G = np.linalg.inv(A @ A.T)
                r = np.arange(-12, 13) * h
                p = np.stack(np.meshgrid(r + o[i], r + o[j]), -1).reshape(-1, 2)
                total += 2 * np.sum(np.einsum("ea,ab,eb->e", p, G, p) < 1)
            conta.append(total); media.append(soma * 4 * np.pi / h**2)
        # simplexos percorridos em um cubo de dimensão k + 1, com F afim: trocas de ordem das coordenadas entre a entrada e a saída
        k, L = n - 2, []
        for _ in range(4000):
            x, d = g.uniform(size=k + 1), g.normal(size=k + 1)
            t = np.sort([-x / d, (1 - x) / d], axis=0); a, b = x + t[0].max() * d, x + t[1].min() * d
            i, j = np.triu_indices(k + 1, 1)
            L.append(1 + np.sum((a[i] - a[j]) * (b[i] - b[j]) < 0))
        print("n", n, "faces %.0f" % np.mean(conta), "média exata %.0f" % np.mean(media), "cota %.0f" % (np.sqrt(n * (n - 1) / 2) * 4 * np.pi / h**2),
              "| simplexos por cubo: média %.1f, maior %d, cota %d, (k+1)! = %.0f" % (np.mean(L), max(L), 1 + k * (k + 1) // 2, gamma(k + 2)), flush=True)

if "exercicios" in partes:
    for n in (3, 5, 10, 20):
        x = 0.75 * np.sqrt(dois * np.e); print(n, "exato %.4g" % suportes(n), "assintótico %.4g" % (x**n / np.sqrt(np.pi * n)))
    # projeção ao acaso da curva da parte pca
    g = np.random.default_rng(5); t = np.linspace(0, dois, 600, endpoint=False)
    Y = np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]]).T @ np.linalg.qr(g.normal(size=(30, 30)))[0][:, :10].T
    dd = np.linalg.norm(Y[:, None] - Y[None], axis=2) + np.eye(600)
    for d in (3, 4, 6, 10, 20):
        c = []
        for _ in range(40):
            z = Y @ np.linalg.qr(g.normal(size=(30, d)))[0] * np.sqrt(30 / d)
            c.append((np.linalg.norm(z[:, None] - z[None], axis=2) / dd + np.eye(600)).min())
        print("acaso, d", d, "c mediano %.2f, de %.2f a %.2f" % (np.median(c), min(c), max(c)))
