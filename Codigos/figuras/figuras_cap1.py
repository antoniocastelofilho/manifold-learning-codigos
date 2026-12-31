"""Gera as figuras e os números das tabelas do capítulo 1."""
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
from resumo_distancias import resumo_distancias
from embaralha import embaralha

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
virgula = lambda v: ("%g" % v).replace(".", ",")
acima = lambda D: D[np.triu_indices(len(D), 1)]

# os dois conjuntos de dados do capítulo
rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
limpas = imagens_rotacao(ang)
imagens = limpas + 0.01 * rng.normal(size=limpas.shape)
arq = np.load(raiz / "Codigos/dados/digitos.npz")
digitos, classe = arq["X"].astype(float), arq["y"]


def quadro(a, x, p, vmax=None):
    a.imshow(x.reshape(p, p), cmap="gray_r", vmin=0, vmax=vmax, interpolation="nearest")
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


# amostra dos dados
fig, ax = plt.subplots(2, 8, figsize=(4.8, 1.3), layout="constrained")
for j, i in enumerate(np.linspace(0, 719, 9).astype(int)[:8]):
    quadro(ax[0, j], imagens[i], 32, 1)
    quadro(ax[1, j], digitos[[0, 11, 2, 13, 4, 15, 6, 17][j]], 8, 16)
fig.savefig(raiz / "Figuras/dados.pdf")

# mesmas médias, variâncias e correlação
q = 400
t = 2 * np.pi * np.arange(q) / q
cruz = np.r_[np.c_[rng.uniform(-1, 1, q // 2), np.zeros(q // 2)], np.c_[np.zeros(q // 2), rng.uniform(-1, 1, q // 2)]]
amostras = [rng.normal(size=(q, 2)), np.c_[np.cos(t), np.sin(t)] + 0.03 * rng.normal(size=(q, 2)),
            cruz + 0.03 * rng.normal(size=(q, 2))]
fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.35), layout="constrained")
for a, Y in zip(ax, amostras):
    Y = Y - Y.mean(0)
    Y = Y @ np.linalg.inv(np.linalg.cholesky(Y.T @ Y / q)).T
    print("médias", Y.mean(0).round(12), "covariância", (Y.T @ Y / q).round(12).tolist())
    a.plot(Y[:, 0], Y[:, 1], "o", ms=1.1, color=cores[0], mew=0)
    a.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")
quadro(ax[3], imagens.mean(0), 32, 1)
fig.savefig(raiz / "Figuras/resumos.pdf")
print("distância da média à imagem mais próxima", np.linalg.norm(imagens - imagens.mean(0), axis=1).min(),
      "mediana entre imagens", np.median(acima(distancias(imagens))))

# concentração das distâncias
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for n, est, cor in ((2, ":", "0.45"), (10, "--", cores[1]), (100, "-.", cores[2]), (1000, "-", cores[0])):
    d = acima(distancias(rng.random((1000, n))))
    h, e = np.histogram(d / d.mean(), bins=np.linspace(0, 2.6, 131), density=True)
    a.plot((e[1:] + e[:-1]) / 2, h / h.max(), est, color=cor, lw=1.2, label="$n=%d$" % n)
a.set(xlabel="distância / distância média", yticks=[], ylabel="frequência"); a.spines["left"].set_visible(False)
a.legend(loc="upper right", fontsize=8, handlelength=1.8, borderpad=0)
ns = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
leis = {"uniforme": (lambda n: rng.random((500, n)), "o", cores[0]), "normal": (lambda n: rng.normal(size=(500, n)), "^", cores[1])}
for nome, (lei, m, cor) in leis.items():
    v = [resumo_distancias(distancias(lei(n)))[0] for n in ns]
    b.loglog(ns, v, m, ms=3, color=cor, label=nome)
    print(nome, dict(zip(ns, np.round(np.array(v) * np.sqrt(ns), 3))))
b.loglog(ns, 0.5916 / np.sqrt(ns), "-", color=cores[0], lw=0.8); b.loglog(ns, 0.7071 / np.sqrt(ns), "-", color=cores[1], lw=0.8)
b.set(xlabel="$n$", ylabel="variação relativa"); b.minorticks_off()
b.set_yticks([1, 0.1, 0.01], ["1", "0,1", "0,01"]); b.legend(fontsize=8, handletextpad=0.1, borderpad=0)
fig.savefig(raiz / "Figuras/concentracao.pdf")
for n in (1, 2, 10, 100, 1000, 10000):
    D = distancias(rng.random((500, n))); d = acima(D); r = resumo_distancias(D)
    print("n %5d variação %.4f menor %.4f vizinho %.4f maior %.4f" % (n, r[0], d.min() / d.mean(), r[1], d.max() / d.mean()))

# distância entre uma imagem e a imagem girada
g = np.radians(np.arange(0, 361))
J = imagens_rotacao(g)
d0 = np.linalg.norm(J - J[0], axis=1)
print("1 grau %.3f, 5 graus %.3f, 10 graus %.3f, máximo %.3f em %d, 90: %.2f 180: %.2f" % (d0[1], d0[5], d0[10], d0.max(), d0.argmax(), d0[90], d0[180]))
print("L por volta", np.linalg.norm(np.diff(J, axis=0), axis=1).max() * 360, "mínima", np.linalg.norm(np.diff(J, axis=0), axis=1).min() * 360)
fig, a = plt.subplots(figsize=(3.6, 1.9), layout="constrained")
a.plot(np.arange(361), d0, color=cores[0], lw=1.3)
a.plot(np.arange(41), d0[1] * np.arange(41), "--", color=cores[1], lw=1)
a.set(xlabel="ângulo entre as imagens (graus)", ylabel="distância", ylim=(0, 14)); a.set_xticks([0, 90, 180, 270, 360])
fig.savefig(raiz / "Figuras/angulo.pdf")

# as distâncias nos dados, nos dados embaralhados e em pontos ao acaso
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for a, (nome, X) in zip(ax, (("imagens em rotação", imagens), ("algarismos manuscritos", digitos))):
    casos = (("dados", X, "-", cores[0]), ("embaralhados", embaralha(X, rng), "--", cores[1]),
             ("ao acaso", rng.random(X.shape), ":", "0.4"))
    for rot, Y, est, cor in casos:
        D = distancias(Y); d = acima(D)
        print(nome, rot, "variação %.4f vizinho %.4f média quadrática %.4f média %.4f" % (*resumo_distancias(D), np.mean(d**2), d.mean()),
              "var teórica", 2 * Y.var(0).sum() * len(Y) / (len(Y) - 1))
        h, e = np.histogram(d / d.mean(), bins=np.linspace(0, 1.8, 121), density=True)
        a.plot((e[1:] + e[:-1]) / 2, h / h.max(), est, color=cor, lw=1.2, label=rot)
    a.set(xlabel="distância / distância média", yticks=[]); a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"]); a.set_title(nome, fontsize=9)
ax[0].legend(loc="upper left", fontsize=8, handlelength=1.5, borderpad=0)
fig.savefig(raiz / "Figuras/comparacao.pdf")

# vizinhos: o ângulo e o dígito
D = distancias(imagens); np.fill_diagonal(D, np.inf); v = D.argmin(1)
e = np.degrees(np.abs((ang - ang[v] + np.pi) % (2 * np.pi) - np.pi))
print("ângulo do vizinho: mediana %.3f, máximo %.3f; distância mediana %.3f; ruído %.3f" % (np.median(e), e.max(), np.median(D.min(1)), 0.01 * np.sqrt(2048)))
DL = distancias(limpas); np.fill_diagonal(DL, np.inf); print("sem ruído, vizinho", np.median(DL.min(1)))
D = distancias(digitos); np.fill_diagonal(D, np.inf); v = D.argmin(1)
print("vizinho do mesmo dígito %.4f" % np.mean(classe[v] == classe), "de", len(classe), np.sum(classe[v] != classe))
s = digitos.std(0); print("pixels constantes", np.sum(s == 0), "desvios positivos", np.sort(s[s > 0])[:6].round(3), s.max())
Z = (digitos[:, s > 0] - digitos.mean(0)[s > 0]) / s[s > 0]
DZ = distancias(Z); np.fill_diagonal(DZ, np.inf)
print("padronizados: mesmo dígito %.4f" % np.mean(classe[DZ.argmin(1)] == classe), resumo_distancias(distancias(Z)))
escolhidos = [int(np.flatnonzero(classe == c)[0]) for c in (3, 8)]
errado = int(np.flatnonzero(classe[v] != classe)[0]); escolhidos.append(errado)
fig, ax = plt.subplots(3, 7, figsize=(4.2, 1.9), layout="constrained")
for l, i in enumerate(escolhidos):
    o = np.argsort(D[i]); print(classe[i], classe[o[:5]], D[i][o[:5]].round(1), "mais distante", classe[o[-2]], D[i][o[-2]].round(1))
    for c, k in enumerate([i, *o[:5], o[-2]]):
        quadro(ax[l, c], digitos[k], 8, 16)
        if l == 0:
            ax[l, c].set_title(["dado", "1º", "2º", "3º", "4º", "5º", "último"][c], fontsize=8)
fig.savefig(raiz / "Figuras/vizinhos.pdf")

# exercício: imagens com mais ruído
for sig in (0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    X = limpas + sig * rng.normal(size=limpas.shape); D = distancias(X); r = resumo_distancias(D); np.fill_diagonal(D, np.inf)
    v = D.argmin(1); e = np.degrees(np.abs((ang - ang[v] + np.pi) % (2 * np.pi) - np.pi))
    print("ruído %.2f variação %.3f vizinho %.3f erro mediano %.2f p90 %.1f, sigma raiz(2n) %.2f" % (sig, *r, np.median(e), np.quantile(e, .9), sig * np.sqrt(2048)))
# exercício: normal e bits
for n in (10, 100, 1000):
    print(n, [resumo_distancias(distancias(Y.astype(float)))[0].round(4) for Y in (rng.normal(size=(500, n)), rng.integers(0, 2, (500, n)))],
          np.round([0.5**.5 / n**.5, .5 / n**.5], 4))
# exercício: variáveis padronizadas
P = np.array([[1.60, 60], [1.90, 61], [1.61, 64]]); print("pessoas", distancias(P).round(3).tolist(), distancias(P * [100, 1]).round(2).tolist(), distancias((P - P.mean(0)) / P.std(0)).round(2).tolist(), P.mean(0), P.std(0))
