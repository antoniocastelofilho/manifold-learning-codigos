"""Gera as figuras e os números das tabelas do capítulo 12.

Partes, na linha de comando: imagens, burgers, series, limites, pentagono (cinco minutos), credito (com o arquivo .xls da UCI),
passos (com o arquivo .zip dos dados 256 da UCI), sintetico, exercicios.
Usa NumPy, SciPy e Matplotlib; a parte credito usa também xlrd."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import eigsh, splu
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
import codimensao as cd
from alinha import alinha
from atrasos import atrasos
from cotangentes import cotangentes
from distancias import distancias
from imagens_rotacao import imagens_rotacao
from isomap import isomap
from malha import Malha, euler, bordo, componentes, arestas, projeta, recorta, curvas_do_bordo
from orientavel import orientavel
from paralelo import monta_lote
from superficie import indexada, pesos, arestas_da_malha

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
extra = [a for a in sys.argv[1:] if a.endswith((".xls", ".zip"))]
partes = [a for a in sys.argv[1:] if not a.endswith((".xls", ".zip"))] or ["imagens", "burgers", "series", "limites", "pentagono", "sintetico", "exercicios"]
dois = 2 * np.pi
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))


def salva(nome):
    plt.savefig(raiz / "Figuras" / f"{nome}.pdf")
    plt.close()


def alinhada(X, m, h):
    """Funções locais com bases coerentes, e a fração de pares em contradição."""
    P = monta_lote(X, m, h)
    E, _ = cd.sobrepostos(P)
    P = cd.gira(P, cd.sincroniza(P, E)[0])
    return P, np.mean(cd.concordancia(P, E) < 0)


def malha(P, X, k, lado):
    y, r = cd.leva(P, X[:30])
    return Malha(lambda x: cd.F(P, x), X.shape[1], k, lado).percorre(y[r < 1e-6][:5])


def erro_angulo(a, t):
    """Erro de a como cópia do ângulo t, a menos de início e sentido, em radianos."""
    b = []
    for s in (1, -1):
        e = s * a - t
        b.append(np.abs(np.angle(np.exp(1j * (e - np.angle(np.exp(1j * e).mean()))))))
    return min(b, key=np.mean)


def auc(s, y):
    r, n = rankdata(s), y.sum()
    return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def logistica(Z, y, tr, te):
    A = np.c_[np.ones(len(Z)), (Z - Z[tr].mean(0)) / Z[tr].std(0)]
    w = np.zeros(A.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-A[tr] @ w))
        w -= np.linalg.solve(A[tr].T * (p * (1 - p)) @ A[tr] + 1e-3 * np.eye(len(w)), A[tr].T @ (p - y[tr]) + 1e-3 * w)
    return auc(A[te] @ w, y[te])


if "imagens" in partes:
    g, q = np.random.default_rng(0), 720
    t = np.sort(g.uniform(0, dois, q))
    a = np.linspace(0, dois, 720, endpoint=False)
    L = imagens_rotacao(a)
    dd = np.linalg.norm(L[:, None] - L[None], axis=2) + np.eye(720)
    guarda = {}
    for s in (0.01, 0.1):
        X = imagens_rotacao(t) + s * g.normal(size=(q, 1024))
        mu = X.mean(0)
        _, S, V = np.linalg.svd(X - mu, full_matrices=False)
        print("ruído", s, "variâncias", np.round(S[:8]**2 / np.sum(S**2), 3))
        for d in (2, 3, 4, 5, 6):
            Z, z = (X - mu) @ V[:d].T, (L - mu) @ V[:d].T
            c = ((np.linalg.norm(z[:, None] - z[None], axis=2) + np.eye(720)) / dd).min()
            h = 1.5
            P = cd.monta(Z, 1, h)
            P = cd.gira(P, alinha(P["N"], cd.sobrepostos(P)[1]))
            C = malha(P, Z, d - 1, h / 2)
            A, p = arestas(C), C["P"]
            viz = [[] for _ in p]
            for i, j in A:
                viz[i].append(j); viz[j].append(i)
            o, antes = [0], -1
            while True:
                w = [j for j in viz[o[-1]] if j != antes]
                antes = o[-1]
                if not w or w[0] == 0:
                    break
                o.append(w[0])
            p = p[o]
            e = np.r_[p[1:], p[:1]] - p
            l = np.linalg.norm(e, axis=1)
            ac = np.r_[0, np.cumsum(l)]
            w = np.clip(np.einsum("qen,en->qe", Z[:, None] - p[None], e) / l**2, 0, 1)
            i = np.linalg.norm(Z[:, None] - p - w[:, :, None] * e, axis=2).argmin(1)
            f = dois * (ac[i] + w[np.arange(q), i] * l[i]) / ac[-1]
            e1 = np.degrees(erro_angulo(f, t))
            # coordenadas devolvidas: série de Fourier de X em função de f, e comprimento em R^1024
            J = 12
            base = lambda f: np.concatenate([np.ones((len(f), 1))] + [np.c_[np.cos(j * f), np.sin(j * f)] for j in range(1, J + 1)], 1)
            co = np.linalg.lstsq(base(f), X, rcond=None)[0]
            ff = np.linspace(0, dois, 2001)
            c2 = base(ff) @ co
            ll = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c2, axis=0), axis=1))]
            e2 = np.degrees(erro_angulo(dois * np.interp(f, ff, ll / ll[-1]), t))
            print("  d", d, "c %.2f" % c, "bordo", bordo(C), "volta", len(o), "de", len(C["P"]), "erro com comprimento em R^d %.2f" % e1.mean(), "em R^1024 %.2f" % e2.mean(), "maior %.1f" % e2.max(), flush=True)
            if s == 0.01:
                guarda[d] = (Z, p)
        Z = (X - mu) @ V[:2].T
        print("  ângulo no plano da PCA %.2f" % np.degrees(erro_angulo(np.arctan2(Z[:, 1], Z[:, 0]), t)).mean())
        Y = isomap(distancias(X), 20, 2)[0]
        print("  ângulo no plano do Isomap %.2f" % np.degrees(erro_angulo(np.arctan2(Y[:, 1], Y[:, 0]), t)).mean())
        if s == 0.1:
            ruidosa = X
    fig = plt.figure(figsize=(6.2, 2.1))
    for j in range(6):
        x = fig.add_axes([0.02 + 0.1 * (j % 3), 0.5 - 0.42 * (j // 3), 0.09, 0.38])
        x.imshow(ruidosa[120 * j].reshape(32, 32), cmap="gray"); x.set_axis_off()
    fig.text(0.16, 0.93, "(a) dados", ha="center")
    for u, (i, j, nome) in enumerate([(0, 1, "(b) coordenadas 1 e 2"), (2, 3, "(c) coordenadas 3 e 4")]):
        x = fig.add_axes([0.38 + 0.33 * u, 0.08, 0.28, 0.8])
        Z, p = guarda[4]
        x.plot(Z[:, i], Z[:, j], ".", ms=2.5, c="0.65")
        p = np.r_[p, p[:1]]
        x.plot(p[:, i], p[:, j], c=cores[0], lw=1)
        x.set_aspect("equal"); x.set_title(nome, fontsize=9); x.set_xticks([]); x.set_yticks([])
    salva("cap12_imagens")


def burgers(s, nu, T=0.15, n=128, dt=5e-4):
    """u_t + u u_x = nu u_xx, periódica; início com fase s. Fourier e Runge-Kutta com fator integrante."""
    x = np.arange(n) / n
    k = 2j * np.pi * np.fft.rfftfreq(n, 1 / n)
    corta = np.abs(k.imag) < dois * n / 3
    fase = dois * (x - s[:, None])
    u = np.fft.rfft(np.sin(fase) + 0.5 * np.sin(2 * fase), axis=1)
    N = lambda u: -0.5 * k * corta * np.fft.rfft(np.fft.irfft(u, n, axis=1)**2, axis=1)
    E = np.exp(nu[:, None] * k**2 * dt / 2)
    for _ in range(round(T / dt)):
        a = N(u); b = N(E * (u + dt / 2 * a)); c = N(E * u + dt / 2 * b); d = N(E * E * u + dt * E * c)
        u = E * E * u + dt / 6 * (E * E * a + 2 * E * (b + c) + d)
    return np.fft.irfft(u, n, axis=1)


if "burgers" in partes:
    g, q, d, h = np.random.default_rng(3), 6000, 4, 0.15
    s, nu = g.uniform(size=q + 1000), g.uniform(0.01, 0.05, q + 1000)
    U = burgers(s, nu)
    B = U + 0.02 * g.normal(size=U.shape)
    mu = B[:q].mean(0)
    _, S, V = np.linalg.svd(B[:q] - mu, full_matrices=False)
    print("variâncias", np.round(S[:8]**2 / np.sum(S**2), 4))
    rel = lambda A: np.linalg.norm(A - U[q:], axis=1) / np.linalg.norm(U[q:], axis=1)
    Z = (B - mu) @ V[:d].T
    Z /= rms(np.linalg.norm(Z[:q], axis=1))
    X = Z[:q]
    P, ruim = alinhada(X, 2, h)
    C = malha(P, X, d - 2, h / 2)
    print("suportes", len(P["c"]), "contradição", ruim, "antes do recorte", C["num"])
    C = recorta(C, cKDTree(X).query(C["P"], 3)[0][:, -1] < 0.35 * h)
    print("superfície", C["num"], "chi", euler(C), "arestas (erro, bordo)", bordo(C), "curvas do bordo", curvas_do_bordo(C), "componentes", componentes(C))
    p, T = indexada(C)
    y, A = pesos(X, p, T, projeta)
    print("vértices", len(p), "distância dos dados", rms(np.linalg.norm(X - y, axis=1)))
    L, M = cotangentes(p, T)
    reg = L @ diags(1 / M.diagonal()) @ L
    A2 = pesos(Z[q:], p, T, projeta)[1]
    # lambda escolhido com 1000 dos dados de treino deixados de fora
    r = g.permutation(q)
    tr, va = r[1000:], r[:1000]
    erros = {}
    for lam in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5):
        G = splu((A[tr].T @ A[tr] / len(tr) + lam * reg).tocsc()).solve(np.asarray(A[tr].T @ B[tr] / len(tr)))
        erros[lam] = rms(A[va] @ G - B[va])
    lam = min(erros, key=erros.get)
    print("validação", erros, "lambda", lam)
    G = splu((A.T @ A / q + lam * reg).tocsc()).solve(np.asarray(A.T @ B[:q] / q))
    print("campo novo, na superfície: %.4f" % rel(A2 @ G).mean())
    pc = {k: rel((B[q:] - mu) @ V[:k].T @ V[:k] + mu).mean() for k in (2, 4, 6, 8, 10, 12, 14, 16, 20)}
    print("campo novo, PCA:", {k: round(v, 4) for k, v in pc.items()})
    w, Q = eigsh(L.tocsc(), 4, M=M.tocsc(), sigma=-0.01, v0=np.ones(len(p)))
    Q = Q[:, np.argsort(w)]
    e = erro_angulo(np.arctan2(*(A2 @ Q[:, [1, 2]]).T), dois * s[q:]) / dois
    print("autovalores", np.sort(w), "erro em s: médio %.4f maior %.4f" % (e.mean(), e.max()))
    ed, n = np.unique(np.sort(np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]], 1), axis=0, return_counts=True)
    ed = ed[n == 1]
    l = connected_components(coo_matrix((np.ones(len(ed)), ed.T), shape=(len(p),) * 2), directed=False)[1]
    vb = np.unique(ed)
    f = np.zeros(len(p)); f[vb[l[vb] != l[vb[0]]]] = 1
    dentro = np.setdiff1d(np.arange(len(p)), vb)
    f[dentro] = splu(L[dentro][:, dentro].tocsc()).solve(-L[dentro][:, vb] @ f[vb])
    f = f if spearmanr(A @ f, nu[:q])[0] > 0 else 1 - f
    print("ordem de nu: correlação de Spearman %.4f" % spearmanr(A2 @ f, nu[q:])[0])
    for ns in (2, 3, 4, 6):
        j = (np.arange(ns) * 128 / ns).astype(int) + 5
        e = rel(pesos(B[q:][:, j], G[:, j], T, projeta)[1] @ G)
        lin = [rel((np.linalg.lstsq(V[:k][:, j].T, (B[q:][:, j] - mu[j]).T, rcond=None)[0].T) @ V[:k] + mu).mean() for k in range(1, ns + 1)]
        print("sensores", ns, "superfície: média %.4f mediana %.4f 95%% %.4f" % (e.mean(), np.median(e), np.quantile(e, 0.95)), "melhor PCA %.3f com %d" % (min(lin), np.argmin(lin) + 1))
        if ns == 3:
            j3, rec = j, pesos(B[q:][:, j], G[:, j], T, projeta)[1] @ G
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.1), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.35))
    x = np.arange(128) / 128
    for a, b in zip((0, 1), (0.01, 0.05)):
        ax[0].plot(x, burgers(np.array([0.0]), np.array([b]))[0], c=cores[a], label=f"$\\nu=0{{,}}0{int(100 * b)}$")
    ax[0].plot(x, np.sin(dois * x) + 0.5 * np.sin(4 * np.pi * x), ":", c="0.5", label="início")
    ax[0].legend(fontsize=7, handlelength=1.2); ax[0].set_title("(a) campos", fontsize=9); ax[0].set_xlabel("$x$")
    sc = ax[1].scatter(X[:, 0], X[:, 1], c=nu[:q], s=1, cmap="viridis", rasterized=True)
    ax[1].set_aspect("equal"); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].set_title("(b) cor: $\\nu$", fontsize=9)
    i = int(np.argmin(nu[q:q + 200]))
    ax[2].plot(x, U[q + i], c="0.6", lw=2.5, label="exato")
    ax[2].plot(x, rec[i], c=cores[0], lw=1, label="reconstruído")
    ax[2].plot(x[j3], B[q + i, j3], "o", c=cores[1], ms=5, label="medidas")
    ax[2].legend(fontsize=7, handlelength=1.2); ax[2].set_title("(c) três medidas", fontsize=9); ax[2].set_xlabel("$x$")
    salva("cap12_burgers")
    print("figura (c): nu", nu[q + i], "erro", rel(rec)[i])

if "series" in partes:
    g, q, dt = np.random.default_rng(5), 20000, 0.1
    for N, ampl, ruido in ((4, (1, 0.6), 0.0), (4, (1, 0.6), 0.3), (100, (1, 0.6), 0.3)):
        for h in ((0.3,) if N > 4 else (0.1, 0.3)):
            t = dt * np.arange(q + N - 1)
            x = np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1) + ruido * g.normal(size=len(t))
            X = atrasos(x, N, 1)
            mu = X.mean(0)
            _, S, V = np.linalg.svd(X - mu, full_matrices=False)
            Z = (X - mu) @ V[:4].T / np.sqrt(N / 2)
            print("N", N, "ruído", ruido, "variâncias", np.round(S[:7]**2 / q, 4))
            if N == 4:
                continue
            P, ruim = alinhada(Z, 2, h)
            C = malha(P, Z, 2, h / 2)
            print("  superfície", C["num"], "chi", euler(C), bordo(C), "componentes", componentes(C), "contradição %.4f" % ruim, "suportes", len(P["c"]))
            fases = [np.unwrap(np.arctan2(Z[:, 2 * j + 1], Z[:, 2 * j])) for j in (0, 1)]
            print("  frequências", [np.polyfit(t[:q], f, 1)[0] for f in fases], "raios", [np.linalg.norm(Z[:, 2 * j:2 * j + 2], axis=1).mean() for j in (0, 1)])
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.1), gridspec_kw=dict(width_ratios=[1.7, 1, 1], wspace=0.2))
    ax[0].plot(t[:600], x[:600], c="0.7", lw=0.7)
    ax[0].plot(t[:600], (np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1))[:600], c=cores[0], lw=1)
    ax[0].set_xlabel("$t$"); ax[0].set_title("(a) série", fontsize=9)
    for j in (0, 1):
        ax[1 + j].plot(Z[::4, 2 * j], Z[::4, 2 * j + 1], ".", ms=0.6, c=cores[0], rasterized=True)
        ax[1 + j].set_aspect("equal"); ax[1 + j].set_xticks([]); ax[1 + j].set_yticks([])
        ax[1 + j].set_title(["(b) coordenadas 1 e 2", "(c) coordenadas 3 e 4"][j], fontsize=9)
    salva("cap12_series")

if "limites" in partes:
    def campo(u):
        return np.stack([10 * (u[1] - u[0]), u[0] * (28 - u[2]) - u[1], u[0] * u[1] - 8 / 3 * u[2]])
    u, dt, L = np.random.default_rng(0).normal(size=(3, 400)) + np.array([[0], [0], [20.0]]), 0.005, []
    for i in range(12000):
        a = campo(u); b = campo(u + dt / 2 * a); c = campo(u + dt / 2 * b); d = campo(u + dt * c)
        u = u + dt / 6 * (a + 2 * b + 2 * c + d)
        if i >= 2000 and i % 40 == 0:
            L.append(u.T.copy())
    X = np.concatenate(L)
    y = X[np.random.default_rng(1).choice(len(X), 2000)]
    R = 0.3 * 2.0**np.arange(5)
    N = [np.mean(cKDTree(X).query_ball_point(y, r, return_length=True) - 1) for r in R]
    print("Lorenz: pontos", len(X), "vizinhos", N, "expoentes", np.diff(np.log(N)) / np.log(2))
    # duas esferas que se cruzam em uma circunferência
    g, q = np.random.default_rng(2), 12000
    E = g.normal(size=(q, 3)); E /= np.linalg.norm(E, axis=1)[:, None]
    E[: q // 2, 0] += 0.6; E[q // 2:, 0] -= 0.6
    r = np.hypot(E[:, 1], E[:, 2])
    longe = np.hypot(np.abs(E[:, 0]), r - 0.8)           # distância à circunferência
    E += 0.01 * g.normal(size=E.shape)
    h = 0.2
    viz = cKDTree(E).query_ball_point(E, h)
    v = np.array([np.linalg.eigvalsh(np.cov(E[i].T))[0] / np.trace(np.cov(E[i].T)) for i in viz])
    marca = v > 0.05
    print("cruzamento: marcados", marca.sum(), "a menos de h", (longe < h).sum(), "marcados longe", (marca & (longe > h)).sum(), "perto (h/2) não marcados", (~marca & (longe < h / 2)).sum(), "de", (longe < h / 2).sum())
    try:
        P, ruim = alinhada(E, 2, h)
        C = malha(P, E, 1, h / 2)
        print("reconstrução das duas esferas", C["num"], "chi", euler(C), bordo(C), "contradição", ruim)
    except Exception as e:
        print("reconstrução das duas esferas falha:", repr(e)[:100])
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.3), gridspec_kw=dict(wspace=0.1, width_ratios=[1.35, 1]))
    k = np.abs(E[:, 2]) < 0.15
    ax[0].plot(*E[k & ~marca][:, :2].T, ".", ms=2, c="0.6"); ax[0].plot(*E[k & marca][:, :2].T, ".", ms=3, c=cores[1])
    ax[0].set_title("(a) duas esferas, em corte", fontsize=9)
    ax[1].plot(X[::5, 0], X[::5, 2], ".", ms=0.4, c=cores[0], rasterized=True); ax[1].set_title("(b) atrator de Lorenz", fontsize=9)
    for x in ax:
        x.axis("off")
    ax[0].set_aspect("equal")
    salva("cap12_limites")


def pentagono(x):
    """As quatro equações do pentágono articulado e as suas derivadas."""
    q = len(x)
    p = np.concatenate([np.tile([1.0, 0], (q, 1)), x, np.zeros((q, 2))], 1).reshape(q, 5, 2)
    d, J = np.diff(p, axis=1), np.zeros((q, 4, 6))
    for i in range(4):
        if i < 3:
            J[:, i, 2 * i:2 * i + 2] += 2 * d[:, i]
        if i > 0:
            J[:, i, 2 * i - 2:2 * i] -= 2 * d[:, i]
    return np.sum(d * d, 2) - 1, J


def newton(x, passos=30):
    for _ in range(passos):
        g, J = pentagono(x)
        x = x - np.einsum("eak,ek->ea", np.linalg.pinv(J), g)
    return x


if "pentagono" in partes:
    guardado = Path("/tmp/pentagono_cap12.npz")
    if not guardado.exists():
        g, q = np.random.default_rng(4), 60000
        X = newton(1.3 * g.uniform(-1, 1, (4 * q, 6)) + [0.6, 0.4, 0.5, 0, 0, 0])
        X = X[np.abs(pentagono(X)[0]).max(1) < 1e-9]
        w = cKDTree(X).query(X, 30)[0][:, -1]**2      # sorteio com densidade quase uniforme
        X = X[g.choice(len(X), q, replace=False, p=w / w.sum())] + 0.01 * g.normal(size=(q, 6))
        P, ruim = alinhada(X, 2, 0.2)
        print("suportes", len(P["c"]), "contradição", ruim, flush=True)
        C = malha(P, X, 4, 0.125)
        print("superfície", C["num"], "chi", euler(C), bordo(C), "componentes", componentes(C), flush=True)
        p, T = indexada(C)
        np.savez(guardado, p=p, T=T, X=X, nv=len(C["P"]), cP=C["P"])
    D = np.load(guardado)
    p, T, X, v = D["p"], D["T"], D["X"], D["cP"]
    e = np.linalg.norm(np.einsum("eak,ek->ea", np.linalg.pinv(pentagono(v)[1]), pentagono(v)[0]), axis=1)
    print("vértices", len(v), "erro médio %.4f maior %.4f" % (rms(e), e.max()), "triângulos", len(T), "orientável", orientavel(T))
    # as distâncias entre pentágonos
    f = 2 * np.pi / 5 * np.arange(1, 5)
    c = np.cumsum(np.c_[np.cos(f), np.sin(f)], 0)[:3] + [1, 0]
    ini, fim = c.ravel(), (c * [1, -1]).ravel()
    print("equações nas pontas", np.abs(pentagono(np.array([ini, fim]))[0]).max())
    A = arestas_da_malha(p, T)
    a, b = cKDTree(p).query([ini, fim])[1]
    dist, ant = dijkstra(A, directed=False, indices=a, return_predecessors=True)
    cam = [b]
    while cam[-1] != a:
        cam.append(ant[cam[-1]])
    cam = p[cam[::-1]]
    barras = lambda x: np.sqrt(pentagono(x)[0] + 1)
    reta = ini + np.linspace(0, 1, 201)[:, None] * (fim - ini)
    print("caminho: comprimento %.2f reta %.2f passos %d" % (dist[b], np.linalg.norm(fim - ini), len(cam)), "barras no caminho", np.abs(barras(cam) - 1).max(), "na reta: menor barra", barras(reta).min(), "maior distância", dist.max())
    ac = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cam, axis=0), axis=1))]
    d6 = cam[[np.argmin(np.abs(ac - s * ac[-1])) for s in np.linspace(0, 1, 6)]]
    fig, ax = plt.subplots(2, 6, figsize=(6.4, 2.6))
    for j in range(6):
        for l, x in ((0, d6[j]), (1, reta[40 * j])):
            y = np.r_[[[0, 0], [1, 0]], x.reshape(3, 2), [[0, 0]]]
            ax[l, j].plot(*y.T, "-", c=cores[l], lw=1.2); ax[l, j].plot(*y[:5].T, "o", c="k", ms=2.5)
            ax[l, j].set_xlim(-1.15, 2.15); ax[l, j].set_ylim(-1.75, 1.75); ax[l, j].set_aspect("equal"); ax[l, j].axis("off")
    fig.text(0.09, 0.7, "(a)", ha="right"); fig.text(0.09, 0.28, "(b)", ha="right")
    salva("cap12_pentagono")

if "credito" in partes:
    import xlrd
    f = xlrd.open_workbook(extra[0]).sheet_by_index(0)
    A = np.array([f.row_values(i) for i in range(2, f.nrows)], float)
    X, y = A[:, 1:24], A[:, 24].astype(int)
    print("dados", X.shape, "inadimplentes %.3f" % y.mean(), "repetidos", len(X) - len(np.unique(X, axis=0)))
    Y = X.copy()
    Y[:, 0] = np.log(Y[:, 0])
    Y[:, 11:] = np.sign(Y[:, 11:]) * np.log1p(np.abs(Y[:, 11:]) / 1000)
    Y = (Y - Y.mean(0)) / Y.std(0)
    U, S, V = np.linalg.svd(Y, full_matrices=False)
    print("variância acumulada", np.round(np.cumsum(S**2) / np.sum(S**2), 2))
    print("maiores pesos", [[f.row_values(1)[1 + i] for i in np.argsort(-np.abs(V[j]))[:6]] for j in (0, 1)])
    g = np.random.default_rng(0)
    def dimensao(Y, K):
        d = cKDTree(Y).query(Y, K + 1)[0][:, 1:]
        m = np.log(d[:, -1:] / d[:, :-1]).mean(1)
        return 1 / m.mean(), 1 / m
    u, onde = np.unique(Y, axis=0, return_index=True)
    N = (g.normal(size=(len(u), 23)) * S / np.sqrt(len(Y))) @ V
    zeros = (X[onde][:, 11:] == 0).sum(1)
    for K in (10, 50):
        a, b = dimensao(u, K)
        print("K", K, "dimensão %.1f" % a, "gaussiana com a mesma covariância %.1f" % dimensao(N, K)[0], "quartis", np.round(np.quantile(b, [0.1, 0.5, 0.9]), 1), "por zeros", [(z, int(((zeros >= z) & (zeros < w)).sum()), round(1 / np.mean(1 / b[(zeros >= z) & (zeros < w)]), 1)) for z, w in ((0, 1), (1, 4), (4, 8), (8, 13))])
    i = g.permutation(len(X)); tr, te = i[:20000], i[20000:]
    Z = U * S
    aucs = []
    for d in (1, 2, 3, 5, 8, 12, 16, 23):
        k = auc(y[tr][cKDTree(Z[tr, :d]).query(Z[te, :d], 100)[1]].mean(1), y[te])
        aucs.append((d, k, logistica(Z[:, :d], y, tr, te)))
        print("d %d vizinhos %.3f logística %.3f" % aucs[-1], flush=True)
    # taxa de inadimplência no mapa
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.4), gridspec_kw=dict(wspace=0.35))
    lim = [np.quantile(Z[:, j], [0.002, 0.998]) for j in (0, 1)]
    n = ax[0].hexbin(Z[:, 0], Z[:, 1], C=y, gridsize=32, mincnt=10, extent=(*lim[0], *lim[1]), cmap="viridis", linewidths=0.1)
    fig.colorbar(n, ax=ax[0]).outline.set_visible(False)
    ax[0].set_xlabel("coordenada 1"); ax[0].set_ylabel("coordenada 2"); ax[0].set_title("(a) fração que não pagou", fontsize=9)
    aucs = np.array(aucs)
    ax[1].plot(aucs[:, 0], aucs[:, 1], "o-", ms=3.5, c=cores[0], label="100 vizinhos"); ax[1].plot(aucs[:, 0], aucs[:, 2], "s--", ms=3.5, c=cores[1], label="regressão logística")
    ax[1].set_xlabel("$d$"); ax[1].set_ylabel("AUC"); ax[1].legend(fontsize=7); ax[1].set_title("(b) o que se guarda", fontsize=9)
    salva("cap12_credito")

def janelas(X, ref, L=13):
    """Meio segundo de medidas em cada linha; cada sensor de três eixos com tamanho 1 em ref."""
    mu = ref.mean(0)
    e = np.sqrt(((ref - mu).reshape(-1, 15, 3)**2).sum(2).mean(0))
    Y = ((X - mu).reshape(-1, 15, 3) / e[None, :, None]).reshape(-1, 45)
    return np.concatenate([Y[j:len(Y) - L + 1 + j] for j in range(L)], 1) / np.sqrt(L)


def fase(C, Z):
    """Posição de cada ponto de Z ao longo de uma curva fechada, de 0 a 1, e a distância a ela."""
    viz = [[] for _ in C["P"]]
    for a, b in arestas(C):
        viz[a].append(b); viz[b].append(a)
    c = [0, viz[0][0]]
    while c[-1] != 0:
        a, b = viz[c[-1]]
        c.append(b if a == c[-2] else a)
    Q, R = C["P"][c[:-1]], C["P"][c[1:]]
    s = np.linalg.norm(R - Q, axis=1)
    u = np.clip(np.einsum("qen,en->qe", Z[:, None] - Q[None], R - Q) / s**2, 0, 1)
    d = np.linalg.norm(Q[None] + u[..., None] * (R - Q)[None] - Z[:, None], axis=2)
    k = d.argmin(1); i = np.arange(len(Z))
    return (np.r_[0, np.cumsum(s)][k] + u[i, k] * s[k]) / s.sum(), d[i, k]


def curva_fechada(Z, h):
    P, ruim = alinhada(Z, 1, h)
    C = malha(P, Z, Z.shape[1] - 1, h / 2)
    g = np.bincount(C["celulas"][1][:, 1], minlength=C["num"][0])
    return C, ruim, bool(np.all(g == 2) and componentes(C) == 1)


if "passos" in partes:
    # Barshan e Altun, Daily and Sports Activities, UCI 256 (CC BY 4.0): atividade 12, corrida na esteira a 8 km/h
    import zipfile
    arq = zipfile.ZipFile([a for a in extra if a.endswith(".zip")][0]); guarda = {}
    for p in range(1, 9):
        X = np.concatenate([np.loadtxt(arq.open("data/a12/p%d/s%02d.txt" % (p, s)), delimiter=",") for s in range(1, 61)])
        Y, T = janelas(X[:6000], X[:6000]), janelas(X[6000:], X[:6000])
        w, V = np.linalg.eigh(Y.T @ Y); V = V[:, ::-1]; Z, W = Y @ V[:, :4], T @ V[:, :4]
        for h in (0.9, 1.2, 1.5):
            C, ruim, fecha = curva_fechada(Z, h); t = ""
            if fecha:
                f, d = fase(C, Z); g, dt = fase(C, W); U = np.unwrap(dois * f) / dois; s = np.sign(U[-1] - U[0])
                b = (f * 40).astype(int) % 40; M = np.array([Y[b == j].mean(0) for j in range(40)]); r = lambda A: 1 - np.sum((T - A)**2) / np.sum(T**2)
                t = "distância %.2f e, no último minuto, %.2f; passadas por segundo %.3f; recuos %d; explicado no último minuto: fase %.3f, PCA com 1 coordenada %.3f, com 4 %.3f" % (rms(d), rms(dt), abs(U[-1] - U[0]) / (len(f) / 25), np.sum(np.diff(U) * s < 0), r(M[(g * 40).astype(int) % 40]), r(np.outer(T @ V[:, 0], V[:, 0])), r(W @ V[:, :4].T))
                if h == 1.2: guarda[p] = (Z, C, f, g, X)
            print("pessoa %d, h=%g: contradições %.3f, %s, fecha: %s. %s" % (p, h, ruim, C["num"], fecha, t), flush=True)
        if p == 5:
            A = cKDTree(Z)
            for K in (30, 100, 300, 600):
                r, i = A.query(Z[::10], K + 1); v = np.mean([np.linalg.eigvalsh(np.cov(Z[j].T))[::-1] for j in i], 0); print("  K=%d: raio %.2f, dimensão %.2f, desvios %s" % (K, np.median(r[:, -1]), 1 / np.mean(np.log(r[:, -1:] / r[:, 1:-1]).sum(1) / (K - 2)), np.round(v**0.5, 2)))
            for nome, S in (("primeiros dois minutos", Z[:3000]), ("dois minutos seguintes", Z[3000:])):
                C2, _, ok = curva_fechada(S, 1.2); print("  %s: fecha %s; distância à curva de todos %.3f" % (nome, ok, rms(fase(guarda[5][1], C2["P"])[1])))
    Z, C, f, g, X = guarda[5]; fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.1), gridspec_kw=dict(width_ratios=(1, 1.35)))
    ax[0].plot(Z[:, 0], Z[:, 1], ".", c="0.7", ms=1, rasterized=True); A = C["P"][arestas(C)]; ax[0].plot(*np.concatenate([A, A[:, :1] * np.nan], 1).reshape(-1, 4).T[:2], c=cores[1], lw=1.3); ax[0].set(aspect="equal", xticks=[], yticks=[], xlabel="1.ª coordenada", ylabel="2.ª coordenada", title="(a)")
    c = 27; x, y = X[6:6000 - 6, c], X[6006:7494, c]; b = (f * 40).astype(int) % 40; m = np.array([x[b == j].mean() for j in range(40)])
    ax[1].plot(g, y, ".", c=cores[0], ms=1.5, rasterized=True); ax[1].plot((np.arange(40) + 0.5) / 40, m, c="k", lw=1.2); ax[1].set(xlabel="fase da passada", ylabel="aceleração (m/s²)", title="(b)", xlim=(0, 1)); fig.tight_layout(); salva("cap12_passos")


if "sintetico" in partes:
    # gerador de M. L. Ribeiro Junior, sem as ausências
    g = np.random.default_rng(42)
    q = 1400
    per = np.r_[np.zeros(q // 2, int), np.ones(q // 2, int)]
    tab = []
    for rep in range(20):
        z = g.multivariate_normal(np.zeros(10), 0.35**np.abs(np.subtract.outer(np.arange(10), np.arange(10))), size=q)
        z[q // 2:, 0] += 0.55; z[q // 2:, 1] -= 0.35; z[q // 2:, 3] += 0.45; z[q // 2:, 6] *= 1.25
        n = np.column_stack([z[:, 0]**2, np.sin(z[:, 1]), z[:, 2] * z[:, 3], np.tanh(z[:, 4]), np.exp(np.clip(z[:, 5], -2, 2) / 2), np.abs(z[:, 6]), z[:, 7]**3 / 3, np.cos(z[:, 8]), z[:, 9] > 0, z[:, 0] * z[:, 6]]) + 0.2 * g.normal(size=(q, 10))
        X = np.column_stack([z @ g.normal(0, 0.55, size=(10, 100)) + 0.75 * g.normal(size=(q, 100)), n, g.normal(size=(q, 10))])
        X = (X - X.mean(0)) / X.std(0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        i = g.permutation(q); tr, te = i[:1000], i[1000:]
        tab.append([logistica((U * S)[:, :d], per, tr, te) for d in (2, 5, 10, 20)] + [logistica(z, per, tr, te)])
    print("sintético, AUC do período com d = 2, 5, 10, 20 e com os fatores", np.round(np.mean(tab, 0), 3), np.round(np.std(tab, 0), 3), "variância acumulada", np.round(np.cumsum(S**2)[[1, 9, 10]] / np.sum(S**2), 2))

if "exercicios" in partes:
    g, dt, q = np.random.default_rng(7), 0.1, 20000
    for N, r in ((4, 1), (4, 13), (25, 1), (50, 1), (100, 1), (200, 1)):
        t = dt * np.arange(q + (N - 1) * r)
        limpo = np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1)
        X = atrasos(limpo + 0.3 * g.normal(size=len(t)), N, r)
        mu = X.mean(0)
        S = np.linalg.svd(X - mu, compute_uv=False)**2 / q
        L = np.linalg.svd(atrasos(limpo, N, r) - limpo.mean(), compute_uv=False)**2 / q
        print("janela N", N, "atraso %.1f" % (r * dt), "4a variância sem ruído %.4f" % L[3], "razão com o ruído %.2f" % (L[3] / 0.09))
    # letra I: simétrica por meia volta
    t = np.sort(g.uniform(0, dois, 720))
    s = (np.arange(32) - 15.5) / 16
    x, y = np.meshgrid(s, -s)
    deg = lambda u: 0.5 * (1 + np.tanh(u / 0.05))
    I = np.array([(deg(np.cos(a) * x + np.sin(a) * y + 0.15) * deg(0.15 - np.cos(a) * x - np.sin(a) * y) * deg(-np.sin(a) * x + np.cos(a) * y + 0.6) * deg(0.6 + np.sin(a) * x - np.cos(a) * y)).ravel() for a in t])
    I += 0.01 * g.normal(size=I.shape)
    _, S, V = np.linalg.svd(I - I.mean(0), full_matrices=False)
    print("letra I: variâncias", np.round(S[:8]**2 / np.sum(S**2), 3))
    Z = (I - I.mean(0)) @ V[:4].T
    print("  erro do ângulo do 1o par com 2t: %.2f graus" % np.degrees(erro_angulo(np.arctan2(Z[:, 1], Z[:, 0]), 2 * t)).mean())
    # Seção 12.2: ângulos sorteados ou igualmente espaçados, e o ângulo polar no primeiro par
    g = np.random.default_rng(0)
    for nome, t in (("sorteados", np.sort(g.uniform(0, dois, 720))), ("espaçados", dois * np.arange(720) / 720)):
        X = imagens_rotacao(t)
        X = X + 0.1 * g.normal(size=X.shape)
        U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
        print("ângulos", nome, "erro polar %.2f graus" % np.degrees(erro_angulo(np.arctan2(U[:, 1] * S[1], U[:, 0] * S[0]), t)).mean())
    # duas esferas com centros a 1,8
    g, q, c = np.random.default_rng(2), 12000, 0.9
    E = g.normal(size=(q, 3)); E /= np.linalg.norm(E, axis=1)[:, None]
    E[: q // 2, 0] += c; E[q // 2:, 0] -= c
    longe = np.hypot(np.abs(E[:, 0]), np.hypot(E[:, 1], E[:, 2]) - np.sqrt(1 - c * c))
    E += 0.01 * g.normal(size=E.shape)
    v = np.array([np.linalg.eigvalsh(np.cov(E[i].T))[0] / np.trace(np.cov(E[i].T)) for i in cKDTree(E).query_ball_point(E, 0.2)])
    for lim in (0.05, 0.02):
        print("esferas a 1,8, limiar", lim, "perto não marcados", ((v <= lim) & (longe < 0.1)).sum(), "de", (longe < 0.1).sum(), "marcados longe", ((v > lim) & (longe > 0.2)).sum())
    # reconstrução do toro com outras janelas
    from roteiro import roteiro
    for N in (50, 75, 100, 200):
        g = np.random.default_rng(5)
        t = 0.1 * np.arange(20000 + N - 1)
        x = np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1) + 0.3 * g.normal(size=len(t))
        C = roteiro(atrasos(x, N, 1) / np.sqrt(N / 2), 4, 2, 0.3)[0]
        print("janela", N, "chi", euler(C), "arestas (erro, bordo)", bordo(C))
