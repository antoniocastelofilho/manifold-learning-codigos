"""Gera as figuras e os números das tabelas do capítulo 3."""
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
from dimensao_pca import dimensao_pca
from dimensao_distancias import dimensao_distancias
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


def ruido(X, sigma):
    return X + sigma * rng.normal(size=X.shape)


def bola(A, i, D, K):
    return A[np.argsort(D[i])[:K + 1]]


def moda(m):
    v, c = np.unique(m, return_counts=True)
    return v[c.argmax()], c.max() / len(m)


# uma superfície, um plano tangente e a normal
f = lambda x, y: 0.9 - 0.35 * x**2 - 0.2 * y**2 + 0.12 * x * y
p = np.array([0.35, -0.3]); z = f(*p)
gx, gy = -0.7 * p[0] + 0.12 * p[1], -0.4 * p[1] + 0.12 * p[0]
fig = plt.figure(figsize=(3.4, 2.5)); a = fig.add_subplot(projection="3d", computed_zorder=False)
u, v = np.meshgrid(np.linspace(-1.2, 1.2, 25), np.linspace(-1.2, 1.2, 25))
a.plot_surface(u, v, f(u, v), color="#9CC9E3", lw=0.2, edgecolor="white", alpha=1, zorder=1)
u, v = np.meshgrid([-0.55, 0.55], [-0.55, 0.55])
a.plot_surface(p[0] + u, p[1] + v, z + gx * u + gy * v + 0.01, color=cores[1], alpha=0.45, zorder=2)
N = np.array([-gx, -gy, 1]); N /= np.linalg.norm(N)
o = np.array([*p, z])
for w, nome in ((N * 0.75, r"$N_p$"), (np.array([1, 0, gx]) * 0.5, None), (np.array([0, 1, gy]) * 0.5, None)):
    a.quiver(*o, *w, color="0.15", lw=1, arrow_length_ratio=0.15, zorder=3)
    if nome: a.text(*(o + 1.12 * w), nome, zorder=4)
a.text(*(o + [0.6, -0.5, 0.6 * gx - 0.5 * gy - 0.02]), r"$T_p$", zorder=4)
a.text(*(o + [-0.17, -0.05, 0.06]), r"$p$", zorder=4)
a.text(-1.15, -1.0, f(-1.15, -1.0) - 0.28, r"$\mathcal{M}$", zorder=4)
a.set_axis_off(); a.view_init(28, -62); a.set_box_aspect((1, 1, 0.55), zoom=1.45)
fig.savefig(raiz / "Figuras/tangente.pdf")

# alcance: tubo e eixo medial de uma curva fechada
from scipy.spatial import Voronoi
# dois arcos de raio 1, ligados por dois arcos de raio 1 com a curvatura contrária
H, cx = 1.5, np.sqrt(1.75)
a0 = np.linspace(-(np.pi - np.arctan2(H, cx)), np.pi - np.arctan2(H, cx), 1201)[:-1]
b0 = np.linspace(-np.arctan2(H, cx), -np.pi + np.arctan2(H, cx), 401)[:-1]
c = np.r_[np.c_[cx + np.cos(a0), np.sin(a0)], np.c_[np.cos(b0), H + np.sin(b0)]]
c = np.r_[c, -c]; m0 = len(c)
T = np.roll(c, -1, 0) - np.roll(c, 1, 0); T /= np.linalg.norm(T, axis=1)[:, None]
N = np.c_[-T[:, 1], T[:, 0]]
g = distancias(c); h = np.abs((c[None] - c[:, None]) @ N[:, :, None])[:, :, 0]
g2 = g**2 / (2 * h + 1e-300); np.fill_diagonal(g2, np.inf)
rM = g2.min(); i, j = np.unravel_index(g2.argmin(), g2.shape)
dt = np.linalg.norm(np.roll(c, -1, 0) - np.roll(c, 1, 0), axis=1) / 2
kap = np.linalg.norm(np.roll(T, -1, 0) - np.roll(T, 1, 0), axis=1) / 2 / dt
print("curva: alcance %.3f, menor raio de curvatura %.3f, metade do estreito %.3f" % (rM, 1 / kap.max(), H - 1))
V = Voronoi(c); W = V.vertices
from matplotlib.path import Path as Caminho
d = np.sqrt(((W[:, None] - c[None])**2).sum(2))
sep = np.array([g[np.ix_(k, k)].max() for k in (np.argsort(d, axis=1)[:, :3])])
ok = (sep > 0.05) & (np.abs(W) < 2.6).all(1)
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
for a, raio in zip(ax, (0.6 * rM, None)):
    if raio:
        a.fill(*(c + raio * N).T, color="#F0D9C4"); a.fill(*(c - raio * N).T, color="#F0D9C4")
        a.fill(*(c + raio * N).T, color="white")
        for k in range(0, m0, 80):
            a.plot(*np.c_[c[k] - raio * N[k], c[k] + raio * N[k]], color=cores[1], lw=0.5)
    else:
        a.plot(*W[ok].T, ".", ms=1.6, color=cores[1])
        k = 1400; a.annotate("", c[k], (c[k][0], 0), arrowprops=dict(arrowstyle="<->", lw=0.8, shrinkA=0, shrinkB=0))
        a.text(0.07, 0.15, r"$r_{\mathcal{M}}$")
    a.plot(*np.r_[c, c[:1]].T, color=cores[0], lw=1.3)
    a.set(aspect="equal", xlim=(-2.65, 2.65), ylim=(-1.45, 1.45)); moldura(a)
fig.savefig(raiz / "Figuras/alcance.pdf")

# o mesmo ponto em três escalas
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75), layout="constrained")
th = rng.uniform(0, 2 * np.pi, 30000); C = ruido(np.c_[np.cos(th), np.sin(th)], 0.01)
for a, w, nome in zip(ax, (0.02, 0.2, 2.1), ("pequena", "média", "grande")):
    k = (np.abs(C[:, 0]) < w) & (np.abs(C[:, 1] - (1 if w < 2 else 0)) < w)
    B = C[k]; B = B[:600] if w < 2 else B[:1500]
    a.plot(*B.T, "o", ms=1.4 if w > 0.02 else 2, color=cores[0], mew=0)
    a.set(aspect="equal", xlim=(-w, w), ylim=((1 if w < 2 else 0) - w, (1 if w < 2 else 0) + w))
    a.set_title("escala " + nome, fontsize=9); moldura(a)
fig.savefig(raiz / "Figuras/escalas.pdf")

# os sete conjuntos
q = 2000
a1, a2 = rng.uniform(0, 2 * np.pi, (2, q))
toro = np.c_[np.cos(a1), np.sin(a1), 0.6 * np.cos(a2), 0.6 * np.sin(a2)]
e = rng.normal(size=(2, q, 3)); e /= np.linalg.norm(e, axis=2, keepdims=True)
O = np.linalg.qr(rng.normal(size=(32, 32)))[0]
conj = {"imagens em rotação": (imagens, 1), "rolo suíço": (ruido(rolo, 0.3), 2),
    "toro, s=0,01": (ruido(toro, 0.01), 2), "toro, s=0,05": (ruido(toro, 0.05), 2),
    "S2 x S2": (ruido(np.c_[e[0], e[1], np.zeros((q, 26))] @ O, 0.01), 4),
    "cubo": (rng.random((q, 10)), 10), "algarismos": (digitos, None)}
escala = (5, 10, 20, 40, 80, 160); curva = {}
for nome, (X, m) in conj.items():
    D = distancias(X); idx = np.arange(0, len(X), max(1, len(X) // 300))
    P = {K: moda(dimensao_pca(X, D, K, idx)) for K in escala[1:]}
    E = {K: dimensao_distancias(D, K) for K in (2, *escala)}
    curva[nome] = P, E
    print("%-20s n=%4d q=%d pca" % (nome, X.shape[1], len(X)), {K: "%d (%.0f%%)" % (a, 100 * b) for K, (a, b) in P.items()},
          "dist", {K: "%.1f" % v for K, v in E.items()})

# espectro local das imagens
D = distancias(imagens); fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for K, cor, marca in zip((10, 40, 160), cores, "os^"):
    S = np.array([np.linalg.svd((B := bola(imagens, i, D, K)) - B.mean(0), compute_uv=False)[:8] / np.sqrt(K + 1) for i in range(0, 720, 5)])
    ax[0].semilogy(range(1, 9), np.median(S, 0), marca + "-", ms=3, lw=1, color=cor, label="$K=%d$" % K)
    raio = np.median(np.sort(D, 1)[:, K]); print("imagens K=%d raio %.2f, valores" % (K, raio), np.round(np.median(S, 0)[:4], 3), "limiar %.3f" % (0.01 * (1 + np.sqrt(1024 / K))))
ax[0].set(xlabel="posição $k$", ylabel="desvio padrão na direção $k$", title="imagens em rotação"); ax[0].legend()
Dt = distancias(conj["toro, s=0,05"][0]); X = conj["toro, s=0,05"][0]
for K, cor, marca in zip((10, 80, 640), cores, "os^"):
    S = np.array([np.linalg.svd((B := bola(X, i, Dt, K)) - B.mean(0), compute_uv=False) / np.sqrt(K + 1) for i in range(0, q, 10)])
    ax[1].semilogy(range(1, 5), np.median(S, 0), marca + "-", ms=3, lw=1, color=cor, label="$K=%d$" % K)
    print("toro K=%d" % K, np.round(np.median(S, 0), 3), "raio %.2f" % np.median(np.sort(Dt, 1)[:, K]))
ax[1].set(xlabel="posição $k$", xticks=range(1, 5), title=r"toro, $\sigma=0{,}05$", ylim=(0.02, 2)); ax[1].legend(ncol=3, fontsize=7, handlelength=1, columnspacing=0.8, loc="upper center")
ax[1].set(yticks=[0.1, 1]); ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
for a in ax: a.title.set_fontsize(9)
fig.savefig(raiz / "Figuras/espectro_local.pdf")

# dimensão e escala
fig, ax = plt.subplots(1, 3, figsize=(4.8, 2.1), layout="constrained")
for a, nome, t in zip(ax, ("imagens em rotação", "toro, s=0,05", "algarismos"), ("imagens", r"toro, $\sigma=0{,}05$", "algarismos")):
    P, E = curva[nome]
    a.semilogx(list(E), list(E.values()), "o-", ms=3, lw=1, color=cores[0], label="distâncias")
    a.semilogx(list(P), [v[0] for v in P.values()], "s--", ms=3, lw=1, color=cores[1], label="PCA local")
    if conj[nome][1]: a.axhline(conj[nome][1], color="0.6", lw=0.7, zorder=0)
    a.set(xlabel="$K$", title=t, xticks=[2, 10, 40, 160], xticklabels=[2, 10, 40, 160], ylim=(0, None)); a.minorticks_off(); a.title.set_fontsize(9)
ax[0].set_ylabel("dimensão"); ax[0].legend(fontsize=8)
fig.savefig(raiz / "Figuras/dimensao_escala.pdf")

# retirar o ruído com a projeção na curva limpa
f = np.arange(14400) * 2 * np.pi / 14400; G = imagens_rotacao(f); g2 = np.sum(G**2, 1)
for sg in (0.01, 0.1):
    I = limpas + sg * np.random.default_rng(5).normal(size=limpas.shape) if sg > 0.01 else imagens
    j = np.argmin(g2 - 2 * I @ G.T, axis=1)
    print("projeção s=%.2f: antes %.3f depois %.4f" % (sg, np.sqrt(np.mean(np.sum((I - limpas)**2, 1))), np.sqrt(np.mean(np.sum((G[j] - limpas)**2, 1)))))

# erro do plano tangente do toro e a escala
for sg in (0.0, 0.01, 0.05):
    X = ruido(toro, sg); D = distancias(X); linha = []
    for K in (5, 10, 20, 40, 80, 160, 320):
        e = []
        for i in range(0, q, 10):
            B = bola(X, i, D, K); V = np.linalg.svd(B - B.mean(0))[2][:2]
            T = np.array([[-np.sin(a1[i]), np.cos(a1[i]), 0, 0], [0, 0, -np.sin(a2[i]), np.cos(a2[i])]])
            e.append(np.linalg.norm(V.T @ V - T.T @ T))
        linha.append("%d: %.3f (r=%.2f)" % (K, np.mean(e), np.median(np.sort(D, 1)[:, K])))
    print("tangente s=%.2f" % sg, linha)
