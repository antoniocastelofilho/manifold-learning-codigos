"""Gera as figuras e os números das tabelas do capítulo 8.

Partes, na linha de comando: plano, ordem, janela (com o ruído: janela 0.02; guarda os números em
Codigos/dados/janela.json), figura_janela, superficies, exercicios."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from alinha import alinha
from codimensao import monta, sobrepostos, gira, concordancia, F, leva, secao, leva_secao
from continua import continua
from malha import Malha, euler, bordo, componentes, triangulos, area, projeta, recorta, curvas_do_bordo

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
nums = [float(a) for a in sys.argv[1:] if a[0].isdigit()]
partes = [a for a in sys.argv[1:] if not a[0].isdigit()] or ["plano", "ordem", "janela", "figura_janela", "superficies", "exercicios"]
rms = lambda d: np.sqrt(np.mean(d**2))
dois = 2 * np.pi
raio = 0.6


def toro(t):
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), raio * np.cos(t[:, 1]), raio * np.sin(t[:, 1])]


def dist_toro(x):
    return np.hypot(np.hypot(x[:, 0], x[:, 1]) - 1, np.hypot(x[:, 2], x[:, 3]) - raio)


def angulos(x):
    return np.arctan2(x[:, 1], x[:, 0]), np.arctan2(x[:, 3], x[:, 2])


def exata(x):
    return np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - raio**2], 1)


def funcao(X, m, h):
    """Função do capítulo 7, com as bases alinhadas em largura, e três pontos dos seus zeros."""
    P = monta(X, m, h); E, V = sobrepostos(P); P = gira(P, alinha(P["N"], V)); z, s = leva(P, X[:20])
    return P, np.mean(concordancia(P, E) <= 0), z[s < 1e-6][:3]


def rolo(q=12000, sg=0.008, s=3):
    r = np.random.default_rng(s); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q)
    return np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + sg * r.normal(size=(q, 3))


def mobius(u, v):
    return np.stack([(1 + v * np.cos(u / 2)) * np.cos(u), (1 + v * np.cos(u / 2)) * np.sin(u), v * np.sin(u / 2)], 1)


if "plano" in partes:
    f = lambda x: np.array([(x[0]**2 + x[1]**2)**0.5 * 1.0 - 1 - 0.25 * np.cos(3 * np.arctan2(x[1], x[0]))]); h = 0.21; o = np.array([0.03, 0.05])
    g = lambda v: f(np.array(v) * h + o); s = [(int(a), 0) for a in range(9)]; i = [g(v)[0] < 0 for v in s].index(False); V, A = continua(g, (s[i - 1], s[i]))
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3)); a = ax[0]; t = np.linspace(0, dois, 500); c = (1 + 0.25 * np.cos(3 * t)); a.plot(c * np.cos(t), c * np.sin(t), c="0.6", lw=2.2)
    for j in range(-8, 9):
        L = np.array([[j, -8], [j, 8]]) * h + o; a.plot(*L.T, c="0.8", lw=0.4); a.plot(*(L - o)[:, ::-1].T + o[:, None], c="0.8", lw=0.4)
    for j in range(-16, 17):
        p, q = max(-8, -8 + j), min(8, 8 + j); L = np.array([[p, p - j], [q, q - j]]) * h + o; a.plot(*L.T, c="0.8", lw=0.4)
    for C, T in A.items():
        a.fill(*(np.array(C) * h + o).T, color="#dbe9f4", lw=0); L = np.array([V[t] for t in T]) * h + o; a.plot(*L.T, c=cores[1], lw=1.1, zorder=3)
    print("curva plana: %d vértices, %d triângulos cruzados, de %d na caixa" % (len(V), len(A), 2 * 16**2))
    r = np.random.default_rng(4); t = r.uniform(0, dois, 260); c = 1 + 0.25 * np.cos(3 * t); X = np.c_[c * np.cos(t), c * np.sin(t)] + 0.05 * r.normal(size=(260, 2)); S = np.array([[V[p] for p in T] for T in A.values()]) * h + o; d = S[:, 1] - S[:, 0]
    u = np.clip(np.einsum("qen,en->qe", X[:, None] - S[None, :, 0], d) / np.sum(d * d, 1), 0, 1); y = S[None, :, 0] + u[..., None] * d; k = np.argmin(np.sum((y - X[:, None])**2, 2), 1); y = y[np.arange(260), k]; b = ax[1]
    for e in S:
        b.plot(*e.T, c=cores[1], lw=1.1)
    b.plot(*np.stack([X, y, X * np.nan], 1).reshape(-1, 2).T, c="0.5", lw=0.6); b.plot(*X.T, ".", c="k", ms=3); b.plot(*y.T, ".", c=cores[0], ms=3); b.set(xlim=(0.1, 1.35), ylim=(-0.65, 0.6)); a.set(xlim=(-1.4, 1.5), ylim=(-1.45, 1.45))
    for z in ax:
        z.set(xticks=[], yticks=[], aspect="equal"); [w.set(visible=True, lw=0.4, color="0.6") for w in z.spines.values()]
    fig.savefig(raiz / "Figuras/malha_plana.pdf"); plt.close()

if "ordem" in partes:
    for h in (0.4, 0.2, 0.1, 0.05):
        M = Malha(exata, 4, 2, h); C = M.percorre(np.array([[1.0, 0, raio, 0]])); d = dist_toro(C["P"]); T = triangulos(C)[0]
        print("toro exato, h=%g: células %s, V-E+F=%d, defeitos %s; erro médio %.5f, máximo %.5f; área %.3f de %.3f; testados %d; na caixa %.2e" % (h, C["num"], euler(C), bordo(C), rms(d), d.max(), area(T).sum(), 4 * np.pi**2 * raio, M.testados, 50 * (2.4 / h)**2 * (1.6 / h)**2), flush=True)

arquivo = raiz / "Codigos/dados/janela.json"
if "janela" in partes:
    for sg in nums or (0.005, 0.01, 0.02, 0.04, 0.08):
        r = np.random.default_rng(1); X = toro(r.uniform(0, dois, (20000, 2))) + sg * r.normal(size=(20000, 4))
        for h in (0.6, 0.4, 0.3, 0.2, 0.14, 0.1):
            P, v, z = funcao(X, 2, h); C = Malha(lambda x: F(P, x), 4, 2, h / 2).percorre(z); d = dist_toro(C["P"]); T = triangulos(C)[0]; b = bordo(C); certo = euler(C) == 0 and b == (0, 0) and componentes(C) == 1
            x = X[:3000]; y = projeta(x, T)[0]; (u, w), (u2, w2) = angulos(x), angulos(y); g = lambda a: (a + np.pi) % dois - np.pi; tang = np.hypot(g(u - u2), raio * g(w - w2))
            L = dict(sigma=sg, h=h, num=C["num"], chi=euler(C), defeitos=b, certo=bool(certo), rms=rms(d), maximo=d.max(), dados=rms(dist_toro(x)), projetados=rms(dist_toro(y)), tangente=rms(tang), violam=v)
            D = json.loads(arquivo.read_text()) if arquivo.exists() else {}; D["%g %g" % (sg, h)] = L; arquivo.write_text(json.dumps(D, indent=0)); print(L, flush=True)

if "figura_janela" in partes:
    from scipy.optimize import least_squares
    D = [d for d in json.loads(arquivo.read_text()).values()]; B = [d for d in D if d["certo"]]; h, s, e = (np.array([d[k] for d in B]) for k in ("h", "sigma", "rms")); mod = lambda p, h, s: np.exp(p[0]) * h**2 + np.exp(p[1]) * s / np.sqrt(20000 * h**2)
    p = least_squares(lambda p: np.log(mod(p, h, s) / e), [-3, 2]).x; print("modelo: a=%.3f b=%.2f; maior razão entre modelo e erro %.2f" % (*np.exp(p), np.exp(np.abs(np.log(mod(p, h, s) / e)).max())))
    fig, a = plt.subplots(figsize=(3.6, 2.4)); hh = np.geomspace(0.09, 0.45, 60)
    for sg, cor in zip((0.005, 0.01, 0.02, 0.04, 0.08), plt.get_cmap("viridis")(np.linspace(0, 0.85, 5))):
        L = sorted((d["h"], min(d["rms"], 0.4), d["certo"]) for d in D if d["sigma"] == sg); a.plot(hh, mod(p, hh, sg), c=cor, lw=0.8); print("sigma %g: h ótimo do modelo %.3f" % (sg, (np.exp(p[1] - p[0]) * sg / 2 / 20000**0.5)**(1 / 3)))
        a.plot(*np.array([q[:2] for q in L if q[2]]).T, "o", ms=3.5, c=cor, label=("%g" % sg).replace(".", ",")); w = np.array([q[:2] for q in L if not q[2]]).reshape(-1, 2); a.plot(*w.T, "x", ms=5, c=cor)
    a.set(xscale="log", yscale="log", xlabel="$h$", ylabel="erro médio", xticks=[0.1, 0.14, 0.2, 0.3, 0.4, 0.6]); a.minorticks_off(); a.xaxis.set_major_formatter(lambda x, _: ("%g" % x).replace(".", ",")); a.legend(title=r"$\sigma$", fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5)); fig.savefig(raiz / "Figuras/janela.pdf"); plt.close()

if "superficies" in partes:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    X = rolo()
    for h in (0.1, 0.15, 0.2, 0.25, 0.3):
        P, v, z = funcao(X, 2, h); C = Malha(lambda x: F(P, x), 3, 1, min(h / 2, 0.08)).percorre(z); D = recorta(C, cKDTree(X).query(C["P"])[0] < 0.05); print("rolo, h=%g, diâmetro dos suportes %.2f: %s, V-E+F=%d, componentes %d, curvas de bordo %d; violam %.3f" % (h, 2 * P["R"], D["num"], euler(D), componentes(D), curvas_do_bordo(D), v)); fica = D if h == 0.15 else (fica if h > 0.15 else None)
    print("área do rolo: %.3f" % area(triangulos(fica)[0]).sum())
    r = np.random.default_rng(2); Y = mobius(r.uniform(0, dois, 20000), r.uniform(-0.4, 0.4, 20000))

    f = lambda x: secao(P, x, True)
    for nome in ("com bases", "sem bases"):
        P, v, z = funcao(Y, 2, 0.2); M = Malha(lambda x: F(P, x), 3, 1, 0.07) if nome == "com bases" else Malha(f, 3, 1, 0.07, True)
        C = M.percorre(z); D = recorta(C, cKDTree(Y).query(C["P"])[0] < 0.05); print("Möbius,", nome, D["num"], "V-E+F=%d, componentes %d, curvas de bordo %d" % (euler(D), componentes(D), curvas_do_bordo(D)))
    u, w = r.uniform(0, dois, (2, 20000)); Z = np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)
    P = monta(Z, 2, 0.2); z, s, _ = leva_secao(P, Z[:20]); C = Malha(lambda x: secao(P, x, True), 4, 2, 0.1, True).percorre(z[s < 1e-6][:3]); print("Klein, sem bases:", C["num"], "V-E+F=%d, defeitos %s" % (euler(C), bordo(C)))
    P, v, z = funcao(Y, 2, 0.2); fig = plt.figure(figsize=(4.8, 2.1))
    for j, (S, cor, vista, eixo) in enumerate(((fica, "#e8a33d", (12, -78), (0, 2, 1)), (D, "#7fb2d9", (48, -60), (0, 1, 2)))):
        a = fig.add_subplot(1, 2, j + 1, projection="3d"); T = triangulos(S)[0]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; luz = 0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.35, 0.82])); c = np.array(matplotlib.colors.to_rgb(cor)) * luz[:, None]
        a.add_collection3d(Poly3DCollection(T, facecolors=c, edgecolors=c, linewidths=0.05, rasterized=True)); q = T.reshape(-1, 3); b, e = q.min(0), q.max(0); a.set(xlim=(b[0], e[0]), ylim=(b[1], e[1]), zlim=(b[2], e[2])); a.set_box_aspect(e - b, zoom=1.25); a.view_init(*vista); a.set_axis_off()
    fig.savefig(raiz / "Figuras/malhas_dados.pdf"); plt.close()

if "exercicios" in partes:
    esfera = lambda x: np.sum(x**2, 1, keepdims=True) - 1
    for h in (0.4, 0.2, 0.1, 0.05):
        C = Malha(esfera, 3, 1, h).percorre(np.array([[1.0, 0, 0]])); d = np.abs(np.linalg.norm(C["P"], axis=1) - 1); print("esfera, h=%g:" % h, C["num"], "V-E+F=%d, erro médio %.5f, área %.4f de %.4f" % (euler(C), rms(d), area(triangulos(C)[0]).sum(), 4 * np.pi))
    # duas esferas: a continuação só acha a componente em que começa
    duas = lambda x: (np.sum((x - [1.5, 0, 0])**2, 1, keepdims=True) - 1) * (np.sum((x + [1.5, 0, 0])**2, 1, keepdims=True) - 1)
    for p in ([[2.5, 0, 0]], [[2.5, 0, 0], [-2.5, 0, 0]]):
        C = Malha(duas, 3, 1, 0.2).percorre(np.array(p)); print("duas esferas, %d pontos iniciais: V-E+F=%d, componentes %d" % (len(p), euler(C), componentes(C)))
