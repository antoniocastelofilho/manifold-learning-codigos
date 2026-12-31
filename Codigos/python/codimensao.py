"""Reconstrução em qualquer codimensão, com todos os suportes em matrizes.

    P = monta(X, m, h)        funções locais, com os testes de robustez
    gira(P, alinha(...))      troca as bases normais
    F(P, x), leva(P, x)       a função colada e a projeção nos seus zeros
    secao(P, x), leva_secao   o mesmo sem referenciais alinhados
    sincroniza(P)             referenciais escolhidos todos ao mesmo tempo"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import bsr_matrix, diags
from scipy.sparse.linalg import eigsh
from local_k import monomios, funcao_local
from particao import peso


def coeficientes(m, grau):
    return 1 + m if grau == 1 else (m + 1) * (m + 2) // 2


def monta(X, m, h, grau=2, fator=0.75):
    """Suportes em cubos de lado h com dados. Usa grau 1 se há menos de três
    pontos por coeficiente e alarga o conjunto de dados se faltam até para isso.
    P["plano"] é a razão lambda_{m+1} / lambda_m do teste de planicidade."""
    n = X.shape[1]
    c = (np.unique(np.floor(X / h).astype(int), axis=0) + 0.5) * h
    R, arv = fator * np.sqrt(n) * h, cKDTree(X)
    L, graus, plano = [], [], []
    for a, i in zip(c, arv.query_ball_point(c, R)):
        w = peso(np.linalg.norm(X[i] - a, axis=1) / R)
        g = grau
        if len(i) < 3 * coeficientes(m, 2):
            g = 1
        if len(i) < 3 * coeficientes(m, 1):
            d, i = arv.query(a, 3 * coeficientes(m, 1))
            w = peso(d / (1.2 * d.max()))
        L.append(funcao_local(X[i], w, m, R, g))
        Y = (X[i] - L[-1][0]) * np.sqrt(w)[:, None]
        s = np.linalg.svd(Y, compute_uv=False)**2
        plano.append(s[m] / s[m - 1])
        graus.append(g)
    p, T, N, a = (np.stack(z) for z in zip(*L))
    return dict(c=c, R=R, p=p, T=T, N=N, a=a, m=m, h=h, grau=np.array(graus), plano=np.array(plano))


def sobrepostos(P):
    """Pares de suportes cujos centros distam menos de 1,4 R (o bastante para
    ligar cubos que se tocam só por um vértice), e a lista dos vizinhos."""
    E = cKDTree(P["c"]).query_pairs(1.4 * P["R"], output_type="ndarray")
    V = [[] for _ in P["c"]]
    for i, j in E:
        V[i].append(j)
        V[j].append(i)
    return E, V


def gira(P, O):
    O = np.stack(O)
    return dict(P, N=P["N"] @ O, a=P["a"] @ O)


def concordancia(P, E):
    """Menor valor de w.(N_i^T N_j)w com |w| = 1, em cada par de E."""
    S = np.einsum("eai,eaj->eij", P["N"][E[:, 0]], P["N"][E[:, 1]])
    return np.linalg.eigvalsh((S + S.transpose(0, 2, 1)) / 2)[:, 0]


def pares(P, x):
    L = cKDTree(P["c"]).query_ball_point(x, P["R"])
    i = np.repeat(np.arange(len(x)), [len(l) for l in L])
    j = np.concatenate([np.array(l, int) for l in L])
    w = peso(np.linalg.norm(x[i] - P["c"][j], axis=1) / P["R"])
    s = np.bincount(i, w, len(x))
    return i, j, w / s[i], s > 0


def locais(P, x, i, j):
    """Valores das funções locais e as suas derivadas, nos pares (i, j)."""
    Y, R, m = x[i] - P["p"][j], P["R"], P["m"]
    u = np.einsum("ea,eab->eb", Y, P["T"][j]) / R
    f = np.einsum("ea,eab->eb", Y, P["N"][j]) - np.einsum("ea,eab->eb", monomios(u), P["a"][j])
    a = P["a"][j]
    r, s = np.triu_indices(m)
    G = a[:, 1:m + 1].copy()
    for l, (b, c) in enumerate(zip(r, s)):
        G[:, b] += u[:, [c]] * a[:, m + 1 + l]
        G[:, c] += u[:, [b]] * a[:, m + 1 + l]
    D = P["N"][j].transpose(0, 2, 1) - np.einsum("eak,ena->ekn", G / R, P["T"][j])
    return f, D


def soma(i, z, q):
    s = np.zeros((q,) + z.shape[1:])
    np.add.at(s, i, z)
    return s


def F(P, x, derivada=False):
    """F(x), e a média das derivadas das funções locais, que é DF nos pontos
    em que elas coincidem."""
    i, j, w, ok = pares(P, x)
    f, D = locais(P, x, i, j)
    v = soma(i, w[:, None] * f, len(x))
    v[~ok] = np.nan
    return (v, soma(i, w[:, None, None] * D, len(x))) if derivada else v


def leva(P, x, passos=12):
    """Projeta x nos zeros de F por passos x - DF^+ F. Devolve também |F| no fim."""
    x = x.copy()
    for _ in range(passos):
        v, D = F(P, x, True)
        k = np.isfinite(v[:, 0])
        d = np.einsum("eak,ek->ea", np.linalg.pinv(D[k], rcond=1e-6), v[k])
        x[k] -= d * np.minimum(1, P["h"] / (np.linalg.norm(d, axis=1)[:, None] + 1e-30))
        x[~k] = np.nan
        x[~k] = 1e6
    r = np.linalg.norm(F(P, x), axis=1)
    x[~np.isfinite(r)] = np.nan
    return x, r


def secao(P, x, junto=False):
    """Pi(x) V(x), em que V é a média dos vetores N_i f_i(x) e Pi(x) projeta nas
    k direções principais da média das matrizes N_i N_i^T. Não depende das bases.
    Com junto=True, devolve Pi V e os elementos de Pi, como pede o arquivo malha."""
    i, j, w, ok = pares(P, x)
    f, _ = locais(P, x, i, j)
    N = P["N"][j]
    V = soma(i, w[:, None] * np.einsum("eab,eb->ea", N, f), len(x))
    A = soma(i, w[:, None, None] * np.einsum("eab,ecb->eac", N, N), len(x))
    k = N.shape[2]
    s, U = np.linalg.eigh(A)
    U = U[:, :, -k:]
    v = np.einsum("eab,ecb,ec->ea", U, U, V)
    v[~ok] = np.nan
    if junto:
        return np.c_[v, np.einsum("eab,ecb->eac", U, U).reshape(len(x), -1)]
    return v, s[:, -k] - s[:, -k - 1]


def leva_secao(P, x, passos=20):
    x = x.copy()
    for _ in range(passos):
        v = secao(P, x)[0]
        k = np.isfinite(v[:, 0])
        x[k] -= v[k]
        x[~k] = 1e6
    v, s = secao(P, x)
    x[~np.isfinite(v[:, 0])] = np.nan
    return x, np.linalg.norm(v, axis=1), s


def sincroniza(P, E):
    """Matrizes O[i] que tornam pequena a soma de |N_i O_i - N_j O_j|^2 nos pares,
    pelos k primeiros autovetores da matriz normalizada dos blocos N_i^T N_j."""
    r, k = len(P["c"]), P["N"].shape[2]
    S = np.einsum("eai,eaj->eij", P["N"][E[:, 0]], P["N"][E[:, 1]])
    U, _, V = np.linalg.svd(S)
    S = U @ V
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
    B = np.concatenate([S, S.transpose(0, 2, 1)])
    o = np.lexsort((j, i))
    ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=r))]
    M = bsr_matrix((B[o], j[o], ptr), shape=(r * k, r * k)).tocsr()
    d = diags(np.repeat(1 / np.sqrt(np.maximum(np.bincount(i, minlength=r), 1)), k))
    M = d @ M @ d
    # autovalores repetidos: matriz cheia se possível; se não, pedem-se pares a mais
    if r * k <= 2000:
        w, Z = np.linalg.eigh(M.toarray())
    else:
        v0 = np.random.default_rng(0).normal(size=r * k)
        w, Z = eigsh(M, k=3 * k + 4, ncv=100, which="LA", v0=v0)
    w, Z = w[-k:], Z[:, -k:]
    U, _, V = np.linalg.svd((d @ Z).reshape(r, k, k))
    return list(U @ V), w[::-1]
