"""Contas dos exercícios de computação resolvidos no apêndice que não estão nos arquivos figuras_capN.py.

Uso: python exercicios.py 1.18 4.16 ... (sem argumentos, todos). O 5.16 usa scikit-learn e umap-learn."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from distancias import distancias
from imagens_rotacao import imagens_rotacao
quais = sys.argv[1:]
faz = lambda n: not quais or n in quais
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
dois = 2 * np.pi


def erro_angulo(Z, ang):
    t = np.arctan2(Z[:, 1], Z[:, 0]); e = []
    for v in (1, -1):
        d = np.exp(1j * (v * t - ang)); e.append(np.degrees(np.mean(np.abs(np.angle(d / d.mean())))))
    return min(e)


def angulos_e_imagens(semente=0):
    r = np.random.default_rng(semente); a = np.sort(r.uniform(0, dois, 720)); return r, a, imagens_rotacao(a)


if faz("1.18"):
    s = np.arange(64); x, y = np.meshgrid(s, s)
    for rho in (1, 2, 4, 8):
        f = lambda c: np.exp(-((x - c)**2 + (y - 32)**2) / (2 * rho**2)).ravel(); D = np.array([np.linalg.norm(f(20) - f(20 + t)) for t in range(0, 33)])
        print("1.18 rho=%d: distância / limite" % rho, {t: round(D[t] / (np.sqrt(2 * np.pi) * rho), 3) for t in (1, 2, 4, 8, 16, 24)}, "fórmula em t=2rho: %.3f" % np.sqrt(1 - np.exp(-1)))

if faz("2.18"):
    for sg in (0.01, 0.05, 0.2):
        r, a, L = angulos_e_imagens(); X = L + sg * r.normal(size=L.shape); m = X.mean(0); U, S, V = np.linalg.svd(X - m, full_matrices=False)
        e = [np.sqrt(np.mean(np.sum((m + (U[:, :d] * S[:d]) @ V[:d] - L)**2, 1))) for d in range(1, 200)]
        print("2.18 ruído %g: melhor d=%d, erro %.3f, do dado %.3f; acima do limiar %d" % (sg, np.argmin(e) + 1, min(e), sg * 32, np.sum(S / 720**0.5 > sg * (1 + np.sqrt(1024 / 720)))))

if faz("3.17"):
    from dimensao_pca import dimensao_pca
    from dimensao_distancias import dimensao_distancias
    for sg in (0, 0.01, 0.03, 0.1):
        r, a, L = angulos_e_imagens(); X = L + sg * r.normal(size=L.shape); D = distancias(X)
        print("3.17 ruído %g:" % sg, [(K, round(dimensao_distancias(D, K), 1), round(float(np.mean(dimensao_pca(X, D, K, range(0, 720, 6)) == 1)), 2)) for K in (5, 10, 20, 40, 80, 160)], "vizinho %.3f" % np.median(np.sort(D, 1)[:, 1]))

if faz("4.16"):
    from isomap import isomap
    from lle import menores
    from ltsa import matriz_ltsa
    r = np.random.default_rng(1); X = r.uniform(0, 1, (3200, 2)) * [3, 2]; X = X[~((np.abs(X[:, 0] - 1.5) < 0.75) & (np.abs(X[:, 1] - 1) < 0.5))][:2000]; D = distancias(X)
    for nome, Z in (("Isomap", isomap(D, 10, 2)[0]), ("LTSA", menores(matriz_ltsa(X, D, 10, 2), 2)[0])):
        A = np.c_[X, np.ones(len(X))]; af = A @ np.linalg.lstsq(A, Z, rcond=None)[0]; B = np.c_[Z, np.ones(len(Z))]; W = B @ np.linalg.lstsq(B, X, rcond=None)[0]
        meio = np.abs(X[:, 1] - 1) < 0.06; dentro = lambda s: np.sort(W[meio & (s * (X[:, 0] - 1.5) > 0), 0]); lx = dentro(1)[0] - dentro(-1)[-1]
        meio = np.abs(X[:, 0] - 1.5) < 0.06; dy = lambda s: np.sort(W[meio & (s * (X[:, 1] - 1) > 0), 1]); ly = dy(1)[0] - dy(-1)[-1]
        print("4.16", nome, "resíduo da melhor função afim %.4f; furo medido %.2f x %.2f (verdadeiro 1,5 x 1)" % (rms(np.linalg.norm(W - X, axis=1)), lx, ly))

if faz("4.17"):
    from grafo import grafo
    from pca_grafo import pca_grafo
    R = []
    for s in range(5):
        r, a, L = angulos_e_imagens(s); X = L + 0.1 * r.normal(size=L.shape); A = X - X.mean(0); D = distancias(X); m1 = np.linalg.eigvalsh(A @ A.T)[-1]

        def lap(K):
            W = np.isfinite(grafo(D, K)) * 1.0; np.fill_diagonal(W, 0); return np.diag(W.sum(1)) - W
        H = [lap(10), sum(lap(k) / k for k in range(1, 11))]
        R.append([[erro_angulo(pca_grafo(A, h, b / (1 - b) * m1 / np.linalg.eigvalsh(h)[-1], 2)[0], a) for b in (0, 0.3, 0.6, 0.9, 0.99)] for h in H])
    print("4.17 beta 0, .3, .6, .9, .99; um grafo", np.mean(R, 0)[0].round(2), "dez escalas", np.mean(R, 0)[1].round(2))

if faz("5.16"):
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.manifold import TSNE
    import umap
    for qa in (20, 200, 2000):
        r = np.random.default_rng(4); c = np.zeros((3, 10)); c[1, 0], c[2, 0] = 15, 100; g = np.repeat([0, 1, 2], (qa, 200, 200)); X = c[g] + np.array([1, 3, 1])[g, None] * r.normal(size=(len(g), 10))
        raio = lambda Z, k: rms(np.linalg.norm(Z[g == k] - Z[g == k].mean(0), axis=1))
        for nome, Z in (("t-SNE", TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)), ("UMAP", umap.UMAP(random_state=0).fit_transform(X))):
            print("5.16", qa, nome, "raio A / raio C no mapa: %.2f (nos dados %.2f); raio B / raio C: %.2f (%.2f)" % (raio(Z, 0) / raio(Z, 2), raio(X, 0) / raio(X, 2), raio(Z, 1) / raio(Z, 2), raio(X, 1) / raio(X, 2)), flush=True)

if faz("5.17"):
    escolhe = lambda X, y: np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / X.std(0))[:20]

    def preve(X, y, T):
        c = [X[y == k].mean(0) for k in (0, 1)]; return np.sum((T - c[1])**2, 1) < np.sum((T - c[0])**2, 1)
    for q in (20, 100, 500, 2500):
        r = np.random.default_rng(0); L = []
        for _ in range(50 if q < 2000 else 10):
            X = r.normal(size=(q, 2000)); y = r.permutation(np.repeat([0, 1], q // 2)); S = escolhe(X, y); a = np.zeros(2)
            for te in r.permutation(q).reshape(5, -1):
                tr = np.setdiff1d(np.arange(q), te)
                for j, s in enumerate((S, escolhe(X[tr], y[tr]))):
                    a[j] += np.mean(preve(X[np.ix_(tr, s)], y[tr], X[np.ix_(te, s)]) == y[te]) / 5
            L.append(a)
        print("5.17 q=%d: acerto com vazamento %.3f, sem %.3f" % (q, *np.mean(L, 0)), flush=True)

if any(faz(n) for n in ("6.15", "6.16", "7.13", "7.14", "8.13", "8.14", "9.14", "10.12", "10.13", "11.11", "11.12", "11.13", "11.14", "12.11", "12.12")):
    import codimensao as cd
    from alinha import alinha
    from malha import Malha, euler, bordo, componentes, recorta, curvas_do_bordo, arestas, projeta
    from paralelo import monta_lote, alinha_niveis, F_blocos
    from superficie import indexada, pesos
    from cotangentes import cotangentes

    def sinc(X, m, h, **k):
        P = monta_lote(X, m, h, **k); E = cd.sobrepostos(P)[0]; P = cd.gira(P, cd.sincroniza(P, E)[0]); return P, np.mean(cd.concordancia(P, E) < 0)

    def malha(P, X, h):
        y, r = cd.leva(P, X[:30]); n, k = X.shape[1], P["N"].shape[2]; return Malha(lambda x: cd.F(P, x), n, k, h).percorre(y[r < 1e-6][:5])

    def curva(C, Z):
        """Posição (0 a 1) ao longo de uma curva fechada e a projeção."""
        viz = [[] for _ in C["P"]]
        for a, b in arestas(C):
            viz[a].append(b); viz[b].append(a)
        c = [0, viz[0][0]]
        while c[-1] != 0:
            a, b = viz[c[-1]]; c.append(b if a == c[-2] else a)
        Q, R = C["P"][c[:-1]], C["P"][c[1:]]; s = np.linalg.norm(R - Q, axis=1)
        u = np.clip(np.einsum("qen,en->qe", Z[:, None] - Q[None], R - Q) / s**2, 0, 1); y = Q[None] + u[..., None] * (R - Q)[None]
        k = np.linalg.norm(y - Z[:, None], axis=2).argmin(1); i = np.arange(len(Z)); return (np.r_[0, np.cumsum(s)][k] + u[i, k] * s[k]) / s.sum(), y[i, k]
    toro4 = lambda t: np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])]

if faz("6.15"):
    from normais import normais
    for K in (6, 10, 20):
        L = []
        for s in range(20):
            r = np.random.default_rng(s); t = r.uniform(0, dois, 800); R = np.repeat([1, 1.1], 400); X = R[:, None] * np.c_[np.cos(t), np.sin(t)]; N = normais(X, cKDTree(X).query(X, K)[1])
            o = np.sign(np.sum(N * X, 1)); L.append([abs(o[:400].mean()), abs(o[400:].mean()), o[:400].mean() * o[400:].mean() > 0])
        print("6.15 K=%d: concordância dentro de cada circunferência %.2f %.2f; mesmo sentido em %d de 20" % ((K,) + tuple(np.mean(L, 0)[:2]) + (sum(l[2] for l in L),)))

if faz("6.16"):
    import adaptativa as ad
    b = 0.08; E = lambda t: np.c_[np.cos(t), b * np.sin(t)]; t = np.random.default_rng(0).uniform(0, dois, 3000); X = E(t); N = np.c_[b * np.cos(t), np.sin(t)]; N /= np.linalg.norm(N, axis=1)[:, None]
    fonte = Path(ad.__file__).read_text().replace("folhas = np.min(N[i] @ N[i].T) < 0", "folhas = False"); sem = {}; exec(compile(fonte, "sem_teste", "exec"), sem)
    from particao import avalia
    c = (np.unique(np.floor(X / 0.8).astype(int), axis=0) + 0.5) * 0.8; T = cKDTree(E(np.linspace(0, dois, 400001))); x0 = E(np.linspace(0, dois, 1000)); e = 1e-5
    for nome, arv in (("com o teste", ad.arvore), ("sem o teste", sem["arvore"])):
        for tol in (1e-1, 3e-2, 1e-2, 1e-3):
            P = [Q for a in c for Q in arv(X, N, a, 0.8, tol, 6)]; F = lambda x: avalia(P, x); x = x0
            for _ in range(5):
                f = F(x); G = np.stack([(F(x + e * u) - F(x - e * u)) / 2 / e for u in np.eye(2)], 1); x = x - (f / np.sum(G * G, 1))[:, None] * G
            d = T.query(np.nan_to_num(x, nan=9))[0]; print("6.16", nome, "tol=%g: %d suportes, erro %.1e, máximo %.1e" % (tol, len(P), rms(d), d.max()))

if faz("7.13"):
    klein = lambda u, w: np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)
    r = np.random.default_rng(4); X = klein(*r.uniform(0, dois, (2, 20000))) + 0.02 * r.normal(size=(20000, 4)); u, w = r.uniform(0, dois, (2, 4000)); e = 1e-6
    A = np.stack([(klein(u + e, w) - klein(u - e, w)) / 2 / e, (klein(u, w + e) - klein(u, w - e)) / 2 / e], 2); Q = np.linalg.qr(A)[0]; z = r.normal(size=(4000, 4)); z -= np.einsum("eab,ecb,ec->ea", Q, Q, z); x = klein(u, w) + 0.05 * z / np.linalg.norm(z, axis=1)[:, None]
    for h in (0.2, 0.3):
        P = cd.monta(X, 2, h); E, V = cd.sobrepostos(P); O = [np.linalg.qr(r.normal(size=(2, 2)))[0] for _ in P["c"]]
        for nome, f in (("acaso", cd.F(cd.gira(P, O), x)), ("largura", cd.F(cd.gira(P, alinha(P["N"], V)), x)), ("sincronizadas", cd.F(cd.gira(P, cd.sincroniza(P, E)[0]), x)), ("sem bases", cd.secao(P, x)[0])):
            q = np.linalg.norm(f, axis=1) / 0.05; print("7.13 h=%g %s: menor razão %.2f, abaixo de 0,5: %.1f%%" % (h, nome, np.nanmin(q), 100 * np.mean(q < 0.5)))

if faz("7.14") or faz("8.14"):
    r, a, L = angulos_e_imagens(); X = L + 0.1 * r.normal(size=L.shape); mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2]
    novos = r.uniform(0, dois, 500); L2 = imagens_rotacao(novos); Y = L2 + 0.1 * r.normal(size=L2.shape)
    for d in (4, 6):
        Z, W = (X - mu) @ V[:d].T, (Y - mu) @ V[:d].T
        for h in (1.2, 1.5, 2.0):
            P, ruim = sinc(Z, 1, h)
            if d == 4:
                C = malha(P, Z, h / 2); f, y = curva(C, Z); e = min(np.degrees(np.mean(np.abs(np.angle(z / z.mean())))) for z in (np.exp(1j * (v * dois * f - a)) for v in (1, -1)))
                print("8.14 h=%g: %s, V-E=%d, componentes %d; erro do ângulo %.2f graus" % (h, C["num"], euler(C), componentes(C), e))
            else:
                y, s = cd.leva(P, W); ok = s < 1e-6; print("7.14 h=%g: contradições %.3f, convergiu %.3f; distância à imagem sem ruído: dado %.2f, PCA com 6 %.2f, curva %.2f" % (h, ruim, ok.mean(), rms(np.linalg.norm(Y - L2, axis=1)), rms(np.linalg.norm(W @ V[:d] + mu - L2, axis=1)), rms(np.linalg.norm(y[ok] @ V[:d] + mu - L2[ok], axis=1))))
    G = imagens_rotacao(dois * np.arange(3600) / 3600); print("7.14 limite: distância das imagens limpas ao espaço de 6 dimensões %.2f" % rms(np.linalg.norm((G - mu) - (G - mu) @ V[:6].T @ V[:6], axis=1)))

if faz("8.13"):
    for q in (6000, 12000, 24000):
        r = np.random.default_rng(3); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q); X = np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + 0.008 * r.normal(size=(q, 3))
        for h in (0.1, 0.15, 0.2, 0.25):
            C = malha(sinc(X, 2, h)[0], X, min(h / 2, 0.08)); d = cKDTree(X).query(C["P"])[0]
            print("8.13 q=%d h=%g:" % (q, h), "; ".join("tau=%g: %d comp., %d curvas, chi %d" % (tau, componentes(D), curvas_do_bordo(D), euler(D)) for tau in (0.035, 0.05, 0.07) for D in [recorta(C, d < tau)]), flush=True)

if faz("9.14"):
    from homologia import rips, reduz

    def laco(X):
        F, e, dim = rips(distancias(X), 2.0); return max(((e[j] - e[i], e[i], e[j]) for i, j in reduz(F)[0].items() if dim[i] == 1), default=(0, 0, 0))
    for m in (0, 1, 5, 10, 20):
        A = []
        for s in range(5):
            r = np.random.default_rng(s); t = r.uniform(0, dois, 80); X = np.c_[np.cos(t), np.sin(t)] + 0.05 * r.normal(size=(80, 2)); Y = np.sqrt(r.uniform(0, 1, m))[:, None] * (lambda a: np.c_[np.cos(a), np.sin(a)])(r.uniform(0, dois, m)); Z = np.r_[X, Y]
            d = np.sort(distancias(Z), 1)[:, 5]; b = d < 2 * np.median(d); A.append(laco(Z)[:1] + laco(Z[b])[:1] + (np.sum(~b[80:]), np.sum(~b[:80])))
        print("9.14 %d pontos a mais: duração %.2f; depois da limpeza %.2f; retirados %.1f deles e %.1f da circunferência" % ((m,) + tuple(np.mean(A, 0))), flush=True)

if faz("10.12") or faz("10.13"):
    from calor import distancia
    from scipy.sparse.linalg import eigsh
    exato = lambda R: indexada(Malha(lambda x: np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - R * R], 1), 4, 2, 0.1).percorre(np.array([[1.0, 0, R, 0]])))

if faz("10.12"):
    for R in (0.6, 1.0):
        P, T = exato(R); L, M = cotangentes(P, T); w, U = eigsh(L.tocsc(), 12, M=M.tocsc(), sigma=-0.01, v0=np.random.default_rng(0).normal(size=len(P))); o = np.argsort(w); w, U = w[o], U[:, o]
        u, v = np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 3], P[:, 2]); print("10.12 raio", R, "autovalores", w[:8].round(3))
        for i in ((1, 2), (3, 4)):
            print("   par", i, "erro ao ler u: %.2f graus; v: %.2f" % (erro_angulo(U[:, i], u), erro_angulo(U[:, i], v)))
        z = [np.exp(1j * (k * v)) for k in (1, 2)]; print("   par (3, 4) lido como 2u: %.2f graus" % erro_angulo(U[:, [3, 4]], 2 * u))

if faz("10.13"):
    S = indexada(Malha(lambda x: np.sum(x**2, 1, keepdims=True) - 1, 3, 1, 0.1).percorre(np.array([[1.0, 0, 0]]))); T4 = exato(0.6); volta = lambda a: np.abs((a + np.pi) % dois - np.pi)
    for c in (1, 4, 16, 64, 256, 1024, 4096):
        P, T = S; d = distancia(P, T, 0, c); e = np.arccos(np.clip(P @ P[0] / np.linalg.norm(P, axis=1) / np.linalg.norm(P[0]), -1, 1)); a = rms(d - e) / rms(e)
        P, T = T4; d = distancia(P, T, 0, c); u, v = np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 3], P[:, 2]); e = np.hypot(volta(u - u[0]), 0.6 * volta(v - v[0])); print("10.13 c=%d: erro relativo na esfera %.4f, no toro %.4f" % (c, a, rms(d - e) / rms(e)), flush=True)

if faz("11.11"):
    g, D = np.random.default_rng(1), 30; amp = [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]; cv = lambda t: np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in amp]).T; Q = np.linalg.qr(g.normal(size=(D, D)))[0][:, :10]
    X = cv(g.uniform(0, dois, 3000)) @ Q.T + 0.1 * g.normal(size=(3000, D)); mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2]; G = cKDTree(cv(np.linspace(0, dois, 4000)) @ Q.T)
    for h in (0.15, 0.3, 0.45, 0.6):
        for d in (3, 4, 5, 6):
            Z = (X - mu) @ V[:d].T
            try:
                P, ruim = sinc(Z, 1, h); C = malha(P, Z, h / 2 if d < 5 else 0.75 * h); b = bordo(C)[1]; print("11.11 h=%g d=%d: %s, pontas %d, componentes %d, erro %.3f, contradições %.3f" % (h, d, C["num"], b, componentes(C), rms(G.query(C["P"] @ V[:d] + mu)[0]), ruim), flush=True)
            except Exception as e:
                print("11.11 h=%g d=%d: falhou" % (h, d), type(e).__name__)

if faz("11.12"):
    from rede import cria, treina, avalia_rede
    from corrige import corrige
    g, q = np.random.default_rng(7), 40000; emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]; X = emb(*g.uniform(0, dois, (2, q))) + 0.01 * g.normal(size=(q, 6)); P, ruim = sinc(X, 2, 0.2); a = np.linspace(0, dois, 500, endpoint=False); G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    for raio in [float(a) for a in sys.argv[2:]] or (0.33, 0.1):
        x = g.normal(size=(80000, 6)); x *= (raio * np.sqrt(g.uniform(size=80000)) / np.linalg.norm(x, axis=1))[:, None]; x += X[g.integers(q, size=80000)]; y = F_blocos(P, x, 1); ok = np.isfinite(y[:, 0]); r = cria([6, 96, 96, 4]); e = treina(r, x[ok], y[ok], 6000)
        for s in (0.1, 0.3, 1.0):
            z = g.uniform(-2, 2, (1000, 6)) if s == 1.0 else X[:1000] + (lambda w: s * w / np.linalg.norm(w, axis=1)[:, None])(g.normal(size=(1000, 6))); y = corrige(lambda t: avalia_rede(r, t, True), z, 30); n = np.linalg.norm(avalia_rede(r, y), axis=1); d = G.query(np.nan_to_num(y, nan=99))[0]; print("11.12 treino até %g, partida a %g (1: ao acaso no cubo de lado 4): chegou a um zero %.3f; desses, a mais de 0,05 do toro: %.4f" % (raio, s, np.mean(n < 1e-3), np.mean(d[n < 1e-3] > 0.05)), flush=True)

if faz("11.13"):
    from rede import cria, treina, avalia_rede
    r0 = np.random.default_rng(0); X = toro4(r0.uniform(0, dois, (4000, 2))) + 0.01 * r0.normal(size=(4000, 4)); Y = toro4(r0.uniform(0, dois, (20000, 2)))
    for d in (2, 3, 4):
        L = []
        for s in range(3):
            r = cria([4, 64, 64, d, 64, 64, 4], s); treina(r, X, X, 8000, 512); e = np.linalg.norm(avalia_rede(r, Y) - Y, axis=1); L.append((rms(e), e.max()))
        print("11.13 código de dimensão %d: erro médio e máximo em três sementes" % d, np.round(L, 3).tolist(), flush=True)

if faz("11.14"):
    from cubos import vertices_perto, conta_kuhn, superficie_dual, betti_cubos
    esf = lambda g, q: (lambda x: x / np.linalg.norm(x, axis=1)[:, None])(g.normal(size=(q, 3)))
    g = np.random.default_rng(32); b = esf(g, 200000); b = b[g.uniform(size=len(b)) < ((1 + 0.45 * b[:, 0]) / 1.45)**2][:50000]; X = np.c_[(1 + 0.45 * b[:, :1]) * esf(g, 50000), 0.45 * b[:, 1:]] + 0.01 * g.normal(size=(50000, 5))
    dist = lambda x: np.abs(np.sqrt((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + np.sum(x[:, 3:5]**2, 1)) - 0.45)
    for h in [float(a) for a in quais if a.startswith("0.")] or (0.17, 0.2, 0.25, 0.3):
        for minimo in (10, 30):
            P = monta_lote(X, 4, h, 1, minimo=minimo); P = alinha_niveis(P)[0]; o = h * 0.3819 * np.sqrt(np.arange(2, 7)); v = vertices_perto(X, h, o); y = F_blocos(P, v * h + o, 1, estende=True)[:, 0]; s = np.sign(y).astype(np.int8); r = betti_cubos(superficie_dual(v, s)); m = cKDTree(X).query_ball_point(P["c"][::20], P["R"], return_length=True)
            print("11.14 h=%g mínimo %d: suportes %d, dados por suporte (mediana) %d, Betti" % (h, minimo, len(P["c"]), np.median(m)), r[0], flush=True)

if faz("12.11"):
    r = np.random.default_rng(0); t = 0.1 * np.arange(20100); x = np.cos(t) + 0.6 * np.cos(2 * t) + 0.1 * r.normal(size=20100)
    X = np.stack([x[i:20000 + i] for i in range(100)], 1)[::4]; mu = X.mean(0); U, S, V = np.linalg.svd(X - mu, full_matrices=False); print("12.11 variâncias", (S[:6]**2 / np.sum(S**2)).round(3)); Z = (X - mu) @ V[:4].T; e = Z.std(); Z = Z / np.sqrt(np.mean(np.sum(Z**2, 1)))
    for m, h in ((1, 0.2), (1, 0.3), (2, 0.2), (2, 0.3)):
        try:
            P, ruim = sinc(Z, m, h); C = malha(P, Z, h / 2); print("12.11 m=%d h=%g:" % (m, h), C["num"], "chi", euler(C), "bordo", bordo(C), "componentes", componentes(C), "contradições %.3f" % ruim, flush=True)
        except Exception as e:
            print("12.11 m=%d h=%g falhou" % (m, h), type(e).__name__)

if faz("12.12"):
    fonte = (Path(__file__).parent / "figuras_cap12.py").read_text(); i = fonte.index("def burgers("); exec(fonte[i:fonte.index('if "burgers" in partes')])
    g = np.random.default_rng(3); a, nu = g.uniform(size=7000), g.uniform(0.005, 0.03, 7000); U = burgers(a, nu); B = U + 0.02 * g.normal(size=U.shape); mu = B[:6000].mean(0); V = np.linalg.svd(B[:6000] - mu, full_matrices=False)[2]
    e = {k: np.mean(np.linalg.norm((B[6000:] - mu) @ V[:k].T @ V[:k] + mu - U[6000:], axis=1) / np.linalg.norm(U[6000:], axis=1)) for k in range(2, 41, 2)}; l = {k: np.mean(np.linalg.norm((U[6000:] - mu) @ V[:k].T @ V[:k] + mu - U[6000:], axis=1) / np.linalg.norm(U[6000:], axis=1)) for k in range(2, 41, 2)}
    print("12.12 erro com ruído", {k: round(v, 4) for k, v in e.items()}); print("12.12 erro sem ruído nos dados novos", {k: round(v, 4) for k, v in l.items()})
    for h in (0.1, 0.15, 0.2):
        Z = (B[:6000] - mu) @ V[:4].T; Z = Z / rms(np.linalg.norm(Z, axis=1)); P, ruim = sinc(Z, 2, h)
        C = malha(P, Z, h / 2); C = recorta(C, cKDTree(Z).query(C["P"], 3)[0][:, -1] < 0.35 * h); print("12.12 h=%g: contradições %.3f, chi %d, curvas de bordo %d, componentes %d" % (h, ruim, euler(C), curvas_do_bordo(C), componentes(C)), flush=True)
