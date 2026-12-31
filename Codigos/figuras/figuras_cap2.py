"""Gera as figuras e os números das tabelas do capítulo 2."""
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
from embaralha import embaralha
from pca import pca
from mds import mds
from discriminante import discriminante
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


def erro_angulo(th):
    """Erro médio do ângulo lido, em graus, com a melhor origem e o melhor sentido."""
    e = []
    for sentido in (1, -1):
        d = np.exp(1j * (sentido * th - ang))
        e.append(np.degrees(np.mean(np.abs(np.angle(d / np.mean(d))))))
    return min(e)


# a melhor reta
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.0), layout="constrained")
P = rng.normal(size=(25, 2)) * [1.5, 0.45] @ np.array([[0.85, 0.53], [-0.53, 0.85]])
P -= P.mean(0)
w = pca(P, 1)[1][0]
for a, v in zip(ax, (w, np.array([np.cos(-0.35), np.sin(-0.35)]))):
    R = np.outer(P @ v, v)
    a.plot([-3.2 * v[0], 3.2 * v[0]], [-3.2 * v[1], 3.2 * v[1]], color=cores[1], lw=1.2)
    a.plot(np.c_[P[:, 0], R[:, 0]].T, np.c_[P[:, 1], R[:, 1]].T, color="0.6", lw=0.7)
    a.plot(*P.T, "o", ms=3, color=cores[0]); a.plot(*R.T, "o", ms=1.8, color=cores[1])
    a.set(aspect="equal", xlim=(-3.2, 3.2), ylim=(-2.1, 2.1)); moldura(a)
    print("reta: erro %.2f, projeções %.2f, total %.2f" % (np.sum((P - R)**2), np.sum(R**2), np.sum(P**2)))
fig.savefig(raiz / "Figuras/reta.pdf")

# espectros
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for a, (nome, X) in zip(ax, (("imagens em rotação", imagens), ("algarismos manuscritos", digitos))):
    s = pca(X, 1)[3]; f = s**2 / np.sum(s**2); F = np.cumsum(f)
    g = [pca(embaralha(X, rng), 1)[3]**2 / np.sum(s**2) for _ in range(5)]
    e = np.mean(g, axis=0)
    print(nome, "frações", np.round(f[:12], 4), "componentes para 50, 90, 95, 99%", [int(np.searchsorted(F, p) + 1) for p in (.5, .9, .95, .99)],
          "acima do embaralhado", int(np.argmax(f < np.max(g, axis=0))), "maior embaralhado %.4f" % e[0], "acumulado 2, 10:", F[1].round(3), F[9].round(3))
    k = np.arange(1, 41)
    a.semilogy(k, f[:40], "o-", ms=2.4, lw=0.8, color=cores[0], label="dados")
    a.semilogy(k, e[:40], "--", lw=1.1, color=cores[1], label="embaralhados")
    a.set(xlabel="$k$"); a.set_title(nome, fontsize=9); a.minorticks_off()
ax[0].set_ylabel("fração da variância"); ax[0].set_yticks([.1, .01, .001, 1e-4], ["10%", "1%", "0,1%", "0,01%"])
ax[1].set_yticks([.1, .01, .001], ["10%", "1%", "0,1%"]); ax[1].legend(fontsize=8, borderpad=0)
fig.savefig(raiz / "Figuras/espectro_pca.pdf")

# coordenadas principais das imagens
media, V, Z, s = pca(imagens, 60)


def imagens_barra(th, p=32, borda=0.05):
    """Outra letra L, com a haste sobre o eixo de rotação e o pé curto."""
    r = (np.arange(p) - (p - 1) / 2) / (p / 2); x, y_ = np.meshgrid(r, -r)
    deg = lambda u: 0.5 * (1 + np.tanh(u / borda)); fx = lambda u, a, b: deg(u - a) * deg(b - u)
    out = []
    for h in th:
        u = np.cos(h) * x + np.sin(h) * y_; v = -np.sin(h) * x + np.cos(h) * y_
        out.append(np.maximum(fx(u, -.12, .12) * fx(v, -.6, .6), fx(u, -.12, .4) * fx(v, -.6, -.36)).ravel())
    return np.array(out)


Zb = pca(imagens_barra(ang), 4)[2]
fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.45), layout="constrained")
for a, W, tit in zip(ax, (Z[:, :2], Z[:, 2:4], Z[:, 4:6], Zb[:, :2]), ("1 e 2", "3 e 4", "5 e 6", "outra letra, 1 e 2")):
    a.scatter(*W.T, c=ang, cmap="twilight", s=2.5, lw=0, rasterized=True); m = abs(W).max() * 1.1
    a.set(xlim=(-m, m), ylim=(-m, m), aspect="equal"); a.set_title(tit, fontsize=8); moldura(a)
    th = np.arctan2(W[:, 1], W[:, 0]); u = np.unwrap(th)
    print("par", tit, "voltas %.2f erro %.1f raio %.2f a %.2f" % ((u[-1] - u[0]) / 2 / np.pi, erro_angulo(th), np.hypot(*W.T).min(), np.hypot(*W.T).max()))
fig.savefig(raiz / "Figuras/pares.pdf")

# previsão pelos harmônicos: 720 ângulos igualmente espaçados, sem ruído
J = imagens_rotacao(2 * np.pi * np.arange(720) / 720)
D2 = distancias(J)**2
g = np.array([np.mean([D2[i, (i + j) % 720] for i in range(0, 720, 5)]) for j in range(720)])
print("dependência só da diferença: desvio relativo", np.max([np.std([D2[i, (i + j) % 720] for i in range(0, 720, 5)]) / g[j] for j in range(5, 716, 5)]))
lam = np.array([-0.5 * np.sum(g * np.cos(2 * np.pi * h * np.arange(720) / 720)) for h in range(1, 12)])
print("harmônicos: fração de cada um (duas componentes)", np.round(2 * lam / (np.sum(pca(J, 1)[3]**2)), 4))
print("espectro uniforme", np.round(pca(J, 1)[3][:14]**2 / np.sum(pca(J, 1)[3]**2), 4))

# imagens das direções e reconstrução
fig, ax = plt.subplots(2, 7, figsize=(4.8, 1.75), layout="constrained")
for j in range(7):
    v = media if j == 0 else V[j - 1]; m = np.abs(v).max()
    ax[0, j].imshow(v.reshape(32, 32), cmap="gray_r" if j == 0 else "RdBu_r", vmin=0 if j == 0 else -m, vmax=1 if j == 0 else m)
    ax[0, j].set_title("média" if j == 0 else "$v_%d$" % j, fontsize=8); moldura(ax[0, j])
i = 100
for j, d in enumerate((1, 2, 4, 10, 20, 40, None)):
    x = imagens[i] if d is None else media + Z[i, :d] @ V[:d]
    ax[1, j].imshow(x.reshape(32, 32), cmap="gray_r", vmin=0, vmax=1)
    ax[1, j].set_title("dado" if d is None else "$d=%d$" % d, fontsize=8); moldura(ax[1, j])
fig.savefig(raiz / "Figuras/direcoes.pdf")

# ruído retirado
m, V2, Z2, s2 = pca(imagens, 200)
e = [np.sqrt(np.mean(np.sum((m + Z2[:, :d] @ V2[:d] - limpas)**2, 1))) for d in range(1, 201)]
print("erro em relação às imagens sem ruído: dado %.3f" % np.sqrt(np.mean(np.sum((imagens - limpas)**2, 1))),
      {d: round(e[d - 1], 3) for d in (2, 4, 10, 20, 30, 40, 50, 60, 80, 100, 200)}, "melhor d", int(np.argmin(e)) + 1, min(e))
print("valores singulares / raiz(q) acima de sigma(1+raiz(n/q))", int(np.sum(s2 / np.sqrt(q) > 0.01 * (1 + np.sqrt(n / q)))), 0.01 * (1 + np.sqrt(n / q)))


# algarismos: vizinhos com poucas coordenadas e discriminante
def acerto(A, B, ca, cb):
    Q = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1) - 2 * A @ B.T
    return np.mean(cb[Q.argmin(1)] == ca)


Zd = pca(digitos, 64)[2]
for d in (1, 2, 3, 5, 10, 20, 30, 64):
    D = distancias(Zd[:, :d]); np.fill_diagonal(D, np.inf)
    print("algarismos, d=%d: vizinho do mesmo algarismo %.3f, variância %.3f" % (d, np.mean(classe[D.argmin(1)] == classe), np.sum(Zd[:, :d]**2) / np.sum(Zd**2)))
r = {}
for k in range(20):
    o = np.random.default_rng(k).permutation(len(digitos)); a, b = o[:1200], o[1200:]
    Y = digitos[:, digitos[a].std(0) > 0]
    W = discriminante(Y[a], classe[a], 9); m, V, _, _ = pca(Y[a], 9)
    for d in (1, 2, 3, 5, 9):
        r.setdefault(d, []).append((acerto((Y[b] - m) @ V[:d].T, (Y[a] - m) @ V[:d].T, classe[b], classe[a]),
                                    acerto(Y[b] @ W[:, :d], Y[a] @ W[:, :d], classe[b], classe[a])))
print("PCA e discriminante, 20 sorteios", {d: (np.mean(v, 0).round(3).tolist(), np.std(v, 0).round(3).tolist()) for d, v in r.items()})
o = np.random.default_rng(0).permutation(len(digitos)); a, b = o[:1200], o[1200:]
Y = digitos[:, digitos[a].std(0) > 0]
W = discriminante(Y[a], classe[a], 2); m, V, _, _ = pca(Y[a], 2)
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.4), layout="constrained")
for e_, U, tit in zip(ax, ((Y[b] - m) @ V.T, (Y[b] - m) @ W), ("componentes principais", "discriminante")):
    e_.scatter(*U.T, s=0)
    for p, c in zip(U, classe[b]):
        e_.text(*p, str(c), color=plt.cm.tab10(c), fontsize=5, ha="center", va="center")
    e_.set_title(tit, fontsize=9); moldura(e_)
fig.savefig(raiz / "Figuras/algarismos_plano.pdf")

# rolo suíço
fig = plt.figure(figsize=(4.8, 2.2), layout="constrained")
a = fig.add_subplot(1, 2, 1, projection="3d")
a.scatter(*rolo.T, c=t, cmap="viridis", s=1.5, lw=0, rasterized=True); a.view_init(12, -72); a.set(xticks=[], yticks=[], zticks=[])
mr, Vr, Zr, sr = pca(rolo, 2)
b = fig.add_subplot(1, 2, 2); b.scatter(*Zr.T, c=t, cmap="viridis", s=2, lw=0, rasterized=True); b.set(aspect="equal"); moldura(b)
fig.savefig(raiz / "Figuras/rolo.pdf")
D = distancias(Zr); np.fill_diagonal(D, np.inf); v = D.argmin(1); D3 = distancias(rolo); np.fill_diagonal(D3, np.inf); v3 = D3.argmin(1)
print("rolo: frações", (sr**2 / np.sum(sr**2)).round(3), "vizinho no plano com |dt|>pi: %.3f; em R3: %.3f" % (np.mean(abs(t - t[v]) > np.pi), np.mean(abs(t - t[v3]) > np.pi)),
      "direções", Vr.round(2).tolist())

# MDS e PCA; projeções ao acaso
Q = pca(digitos[:300], 3)[2]; M = mds(distancias(digitos[:300]), 3)
print("MDS e PCA: maior diferença, a menos de sinais", np.abs(np.abs(M) - np.abs(Q)).max())
D = distancias(imagens)[np.triu_indices(q, 1)]
for d in (10, 50, 200, 800):
    G = rng.normal(size=(n, d)) / np.sqrt(d); c = distancias(imagens @ G)[np.triu_indices(q, 1)] / D
    print("ao acaso d=%d: menor %.2f maior %.2f desvio %.3f" % (d, c.min(), c.max(), c.std()))
    D1 = distancias(digitos @ rng.normal(size=(64, min(d, 64)))); np.fill_diagonal(D1, np.inf); print("   algarismos ao acaso d=%d vizinho %.3f" % (min(d, 64), np.mean(classe[D1.argmin(1)] == classe)))

# exercício: um plano para cada algarismo
o = np.random.default_rng(0).permutation(len(digitos)); a, b = o[:1200], o[1200:]
for d in (0, 2, 5, 10, 15, 20, 30):
    E = []
    for c in range(10):
        m, V, _, _ = pca(digitos[a][classe[a] == c], d); R = digitos[b] - m
        E.append(np.sum(R**2, 1) - np.sum((R @ V.T)**2, 1))
    print("planos por classe d=%d acerto %.3f" % (d, np.mean(np.argmin(E, 0) == classe[b])))
print("vizinho, mesmos dados: %.3f" % acerto(digitos[b], digitos[a], classe[b], classe[a]))

# exercício: rolo suíço mais alto
for alt in (20, 40, 60, 100):
    X = rolo * [1, alt / 20, 1]; _, V, Z, s = pca(X, 2)
    D = distancias(Z); np.fill_diagonal(D, np.inf); v = D.argmin(1)
    print("altura", alt, "frações", (s**2 / np.sum(s**2)).round(2), "vizinho em outra volta %.3f" % np.mean(abs(t - t[v]) > np.pi), "peso da altura", np.abs(V[:, 1]).round(2))

# exercício: mancha que se desloca
p = np.arange(200)
for rho in (0.1, 1, 2, 5, 10, 20, 40):
    X = np.exp(-(p[None, :] - np.linspace(50, 149, 100)[:, None])**2 / (2 * rho**2))
    s = pca(X, 1)[3]; print("largura", rho, "componentes para 95%%: %d" % (np.searchsorted(np.cumsum(s**2) / np.sum(s**2), .95) + 1))
