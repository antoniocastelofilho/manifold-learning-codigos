"""Gera as figuras e os números das tabelas do capítulo 7.

Partes, na linha de comando: curva, toro4, toro6, comparacao, mobius, pentagono, exercicios."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from alinha import alinha
from codimensao import monta, sobrepostos, gira, concordancia, F, leva, secao, leva_secao, sincroniza, locais, pares

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
partes = sys.argv[1:] or ["curva", "toro4", "toro6", "comparacao", "mobius", "pentagono", "exercicios"]
rms = lambda d: np.sqrt(np.mean(d**2))
dois = 2 * np.pi


def curva(t, a=0.44, w=2):
    """Curva fechada que dá w voltas em torno de um toro de raios 1 e a."""
    R = 1 + a * np.cos(w * t)
    return np.c_[R * np.cos(t), R * np.sin(t), a * np.sin(w * t)]


def holonomia(S, q=20000):
    """Ângulo, em graus, com que uma normal levada em paralelo volta ao início."""
    X = S(np.linspace(0, dois, q + 1)); T = np.diff(X, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    v = np.cross(T[0], [0.3, 0.5, 0.8]); v /= np.linalg.norm(v); v0 = v
    for a in [*T[1:], T[0]]:
        v = v - (v @ a) * a; v /= np.linalg.norm(v)
    return np.degrees(np.arctan2(np.cross(v0, v) @ T[0], v @ v0))


def toro(t):
    """Produto de circunferências de raio 1; t tem uma coluna para cada uma."""
    return np.stack([np.cos(t), np.sin(t)], 2).reshape(len(t), -1)


def dist_toro(x):
    return np.sqrt(np.sum((np.linalg.norm(x.reshape(len(x), -1, 2), axis=2) - 1)**2, 1))


def mobius(u, v):
    return np.stack([(1 + v * np.cos(u / 2)) * np.cos(u), (1 + v * np.cos(u / 2)) * np.sin(u), v * np.sin(u / 2)], 1)


def klein(u, v):
    return np.stack([(1 + 0.5 * np.cos(v)) * np.cos(u), (1 + 0.5 * np.cos(v)) * np.sin(u), 0.5 * np.sin(v) * np.cos(u / 2), 0.5 * np.sin(v) * np.sin(u / 2)], 1)


def pentagono(x):
    """As quatro equações do pentágono articulado e as suas derivadas."""
    q = len(x); p = np.concatenate([np.tile([1.0, 0], (q, 1)), x, np.zeros((q, 2))], 1).reshape(q, 5, 2); d = np.diff(p, axis=1); J = np.zeros((q, 4, 6))
    for i in range(4):
        if i < 3:
            J[:, i, 2 * i:2 * i + 2] += 2 * d[:, i]
        if i > 0:
            J[:, i, 2 * i - 2:2 * i] -= 2 * d[:, i]
    return np.sum(d * d, 2) - 1, J


def newton(x, passos=30):
    for _ in range(passos):
        g, J = pentagono(x); x = x - np.einsum("eak,ek->ea", np.linalg.pinv(J), g)
    return x


def normal(S, *u, e=1e-5):
    """Projetores nos espaços normais de uma parametrização, em cada ponto."""
    D = []
    for i in range(len(u)):
        a = [c + e * (j == i) for j, c in enumerate(u)]; b = [c - e * (j == i) for j, c in enumerate(u)]; D.append((S(*a) - S(*b)) / 2 / e)
    Q = np.linalg.qr(np.stack(D, 2))[0]; return np.eye(Q.shape[1]) - Q @ Q.transpose(0, 2, 1)


def desloca(y, Pn, s, r):
    """Pontos a distância s de y, em direções normais sorteadas."""
    v = np.einsum("eab,eb->ea", Pn, r.normal(size=y.shape)); return y + s * v / np.linalg.norm(v, axis=1)[:, None]


def versoes(P, r):
    E, V = sobrepostos(P); k = P["N"].shape[2]; Q = [np.linalg.qr(r.normal(size=(k, k)))[0] for _ in P["c"]]; O, w = sincroniza(P, E)
    return E, w, [("acaso", gira(P, Q)), ("largura", gira(P, alinha(P["N"], V))), ("sincronizados", gira(P, O))]


def razoes(P, r, x, s):
    """|F(x)| / s com cada escolha de referenciais e |seção| / s, com x a distância s da variedade."""
    E, w, L = versoes(P, r); return E, w, L, [np.linalg.norm(F(p, x), axis=1) / s for _, p in L] + [np.linalg.norm(secao(P, x)[0], axis=1) / s]


if "curva" in partes:
    S = curva; print("holonomia da curva: %.0f graus" % holonomia(S)); r = np.random.default_rng(1); X = S(r.uniform(0, dois, 3000)); P = monta(X, 1, 0.2)
    t = np.linspace(0, dois, 721)[:-1]; y = S(t); x = desloca(y, normal(S, t), 0.05, r); E, w, L, q = razoes(P, r, x, 0.05); print(len(P["c"]), "suportes; mínimos de |F|/d:", " ".join("%.3f" % a.min() for a in q))
    for nome, p in L:
        c = concordancia(p, E); print("  ", nome, "pares que violam: %d de %d" % (np.sum(c <= 0), len(E)))
    fig = plt.figure(figsize=(4.8, 2.0)); s = np.linspace(0, dois, 400); C = S(s); b = np.unique(cKDTree(S(t)).query(P["p"])[1], return_index=True)[1]
    for j in (0, 1):
        a = fig.add_subplot(1, 2, j + 1, projection="3d"); a.plot(*C.T, c="0.5", lw=0.8); p = L[j][1]
        for l in (0, 1):
            a.quiver(*p["p"][b].T, *p["N"][b, :, l].T, length=0.3, color=cores[l], lw=0.8, arrow_length_ratio=0)
        a.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), zlim=(-0.6, 0.6)); a.set_box_aspect((1.45, 1.45, 0.6), zoom=1.25); a.view_init(50, -70); a.set_axis_off(); a.set_title(("bases da PCA, ao acaso", "bases alinhadas em largura")[j], fontsize=8, y=1.0)
    fig.savefig(raiz / "Figuras/bases_curva.pdf"); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.5), sharey=True)
    for a, z, nome in zip(ax, q, ("ao acaso", "em largura", "sincronizadas")):
        a.plot(t, z, c=cores[0], lw=0.8); a.set_title(nome, fontsize=8); a.set(xticks=[0, np.pi, dois], ylim=(0, 1.15), xlabel="$t$"); a.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
    ax[0].set(yticks=[0, 0.5, 1], ylabel="$|F|/|v|$"); ax[0].set_yticklabels(["0", "0,5", "1"]); fig.savefig(raiz / "Figuras/costura.pdf"); plt.close()


def erros(l, q, hs, sigmas, x):
    for sg in sigmas:
        r = np.random.default_rng(2); X = toro(r.uniform(0, dois, (q, l))) + sg * r.normal(size=(q, 2 * l))
        for h in hs:
            P = monta(X, l, h); E, V = sobrepostos(P); P = gira(P, alinha(P["N"], V)); z, s = leva(P, x); d = dist_toro(z); b = s < 1e-6; v = concordancia(P, E)
            print("toro de R^%d, ruído %g, h=%g: %d suportes, grau 2 em %.2f; violam %.4f dos pares; convergiu %.3f; erro médio %.5f, máximo %.5f" % (2 * l, sg, h, len(P["c"]), np.mean(P["grau"] == 2), np.mean(v <= 0), b.mean(), rms(d[b]), d[b].max()), flush=True)


if "toro4" in partes:
    r = np.random.default_rng(3); erros(2, 20000, (0.8, 0.4, 0.2, 0.1), (0, 0.01, 0.03), toro(r.uniform(0, dois, (1000, 2))))
    # as duas parcelas do teorema: erro das funções locais sobre a variedade e desalinhamento
    X = toro(r.uniform(0, dois, (20000, 2)))
    for h in (0.6, 0.4, 0.2):
        P = monta(X, 2, h); E, V = sobrepostos(P); P = gira(P, alinha(P["N"], V)); y = toro(r.uniform(0, dois, (1000, 2))); i, j, w, ok = pares(P, y); e = np.linalg.norm(locais(P, y, i, j)[0], axis=1).max(); z, s = leva(P, y)
        print("h=%g: eps=%.5f, erro máximo %.5f, menor concordância de vizinhos %.3f" % (h, e, dist_toro(z).max(), concordancia(P, E).min()))

if "toro6" in partes:
    r = np.random.default_rng(3); erros(3, 40000, (0.8, 0.6, 0.4), (0, 0.03), toro(r.uniform(0, dois, (500, 3))))


def compara(nome, X, m, h, y, Pn, s, dist, fig=None):
    r = np.random.default_rng(5); P = monta(X, m, h); x = desloca(y, Pn, s, r); E, w, L, q = razoes(P, r, x, s)
    print(nome, "h=%g, %d suportes, %d pares; violam:" % (h, len(P["c"]), len(E)), " ".join("%.4f" % np.mean(concordancia(p, E) <= 0) for _, p in L), "; autovalores", np.round(w, 4))
    print("   |F|/d < 0,5 (acaso, largura, sincronizados, seção):", " ".join("%.4f" % np.mean(a < 0.5) for a in q), "; mínimos", " ".join("%.3f" % a.min() for a in q))
    for n, (z, res) in [(n, leva(p, x)) for n, p in L] + [("seção", leva_secao(P, x)[:2])]:
        d = dist(z); b = res < 1e-6; print("  ", n, "convergiu %.3f, erro médio %.5f, máximo %.4f" % (b.mean(), rms(d[b]), d[b].max()), flush=True)
    return x, L, q


def por_arvore(S, a, b):
    u, v = np.meshgrid(a, b); u, v = u.ravel(), v.ravel(); A = cKDTree(S(u, v)); Pn = normal(S, u, v)

    def dist(x):
        d, i = A.query(np.where(np.isfinite(x), x, 1e3)); z = x - S(u[i], v[i]); return np.linalg.norm(np.einsum("eab,eb->ea", Pn[i], np.where(np.isfinite(z), z, 1e3)), axis=1)
    return dist


if "comparacao" in partes:
    r = np.random.default_rng(4); t = r.uniform(0, dois, 3000); y = r.uniform(0, dois, 4000); s = np.linspace(0, dois, 20001)
    A = cKDTree(curva(s)); Ps = normal(curva, s); D = lambda x: (lambda i: np.linalg.norm(np.einsum("eab,eb->ea", Ps[i], x - curva(s[i])), axis=1))(A.query(np.nan_to_num(x, nan=1e3))[1])
    compara("curva", curva(t), 1, 0.2, curva(y), normal(curva, y), 0.05, D)
    f2 = lambda a, b: toro(np.c_[a, b]); a, b = r.uniform(0, dois, (2, 4000)); compara("toro de R^4", toro(r.uniform(0, dois, (20000, 2))), 2, 0.4, f2(a, b), normal(f2, a, b), 0.05, dist_toro)
    u, v = r.uniform(0, dois, (2, 20000)); a, b = r.uniform(0, dois, (2, 4000)); compara("garrafa de Klein", klein(u, v), 2, 0.2, klein(a, b), normal(klein, a, b), 0.05, por_arvore(klein, np.linspace(0, dois, 900), np.linspace(0, dois, 500)))

if "mobius" in partes:
    r = np.random.default_rng(4); u, v = r.uniform(0, dois, 20000), r.uniform(-0.4, 0.4, 20000); g = np.linspace(0, dois, 241), np.linspace(-0.36, 0.36, 41); a, b = [c.ravel() for c in np.meshgrid(*g, indexing="ij")]
    x, L, q = compara("Mobius", mobius(u, v), 2, 0.2, mobius(a, b), normal(mobius, a, b), 0.05, por_arvore(mobius, np.linspace(0, dois, 1200), np.linspace(-0.45, 0.45, 200)))
    fig = plt.figure(figsize=(4.8, 1.9)); M = mobius(a, b).reshape(241, 41, 3)
    for j, (z, nome) in enumerate(((q[1], "em largura"), (q[3], "sem bases"))):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d"); z = np.nan_to_num(z.reshape(241, 41)); cor = plt.get_cmap("Blues")(np.clip(1.15 - z, 0, 1)); ax.plot_surface(*M.transpose(2, 0, 1), facecolors=cor, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, rasterized=True)
        ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), zlim=(-0.6, 0.6)); ax.set_box_aspect((1.45, 1.45, 0.6), zoom=1.25); ax.view_init(48, -60); ax.set_axis_off(); ax.set_title(nome, fontsize=8, y=1.0)
    fig.savefig(raiz / "Figuras/mobius_costura.pdf"); plt.close()

if "pentagono" in partes:
    r = np.random.default_rng(4); X = newton(1.3 * r.uniform(-1, 1, (40000, 6)) + [0.6, 0.4, 0.5, 0, 0, 0]); y = X[:3000]; J = pentagono(y)[1]
    D = lambda x: (lambda c: np.where(np.isfinite(x[:, 0]), np.linalg.norm(newton(c) - c, axis=1), np.nan))(np.where(np.isfinite(x), x, y[:1]))
    for h in (0.3, 0.2):
        compara("pentágono", X, 2, h, y, np.linalg.pinv(J) @ J, 0.05, D)

if "exercicios" in partes:
    # a holonomia muda com a forma da curva
    for a in (0.2, 0.3, 0.4, 0.5):
        print("a=%.1f:" % a, " ".join("w=%d: %.0f;" % (w, holonomia(lambda t: curva(t, a, w))) for w in (1, 2, 3)))
    # dimensão m errada no toro de R^4
    r = np.random.default_rng(6); X = toro(r.uniform(0, dois, (20000, 2)))
    for m in (1, 2, 3):
        P = monta(X, m, 0.4); E, V = sobrepostos(P); P = gira(P, alinha(P["N"], V)); y = X[:1000]; z = np.linalg.norm(F(P, y), axis=1)
        print("m=%d: razão do teste de planicidade, mediana %.4f; |F| médio nos dados %.4f; violam %.4f" % (m, np.median(P["plano"]), rms(z), np.mean(concordancia(P, E) <= 0)))
