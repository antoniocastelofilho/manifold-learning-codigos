"""Topologia de uma hipersuperfície F = 0 de R^n (k = 1) a partir dos sinais de F nos vértices.

    v, s = vertices_perto(X, h, o)      vértices dos cubos perto dos dados
    conta_kuhn(v, s)                    células dos zeros da interpolante, em cada dimensão
    superficie_dual(v, s)               faces que separam sinais opostos
    betti_cubos(Q)                      números de Betti, módulo 2, do complexo destas faces

Na superfície dual, cada vértice da malha é o centro de um cubo. Uma face separa os
cubos de dois vértices vizinhos com sinais opostos. Um cubo de dimensão qualquer é
escrito com coordenadas inteiras: ímpar nos eixos em que tem lado, par nos outros."""
import numpy as np
from numba import njit


def chaves(v, lo, N):
    c = np.zeros(len(v), np.int64)
    for a in range(v.shape[1]):
        c = c * N + (v[:, a] - lo)
    return c


def vertices_perto(X, h, o, camadas=1):
    """Vértices dos cubos com dados e de `camadas` cubos em volta."""
    n = X.shape[1]
    c = np.unique(np.floor((X - o) / h).astype(np.int64), axis=0)
    lo = c.min(0) - camadas
    B = np.zeros(c.max(0) - lo + camadas + 2, bool)
    B[tuple((c - lo).T)] = True
    for a in range(n):
        A = B.copy()
        for d in range(-camadas, camadas + 2):
            A |= np.roll(B, d, a)
        B = A
    return np.argwhere(B) + lo


def tabela(v, s):
    """Sinais em uma caixa cheia: 1, -1 ou 0 (fora do domínio)."""
    lo = v.min(0) - 1
    T = np.zeros(v.max(0) - lo + 2, np.int8)
    T[tuple((v - lo).T)] = s
    return T, lo


def conta_kuhn(v, s):
    """Quantos simplexos de cada dimensão a malha de Kuhn tem com os dois sinais, e quantos
    deles têm algum vértice fora do domínio (deve ser zero)."""
    n = v.shape[1]
    T, lo = tabela(v, s)
    T = T.ravel()
    passo = np.array([int(np.prod(np.array(tabela(v, s)[0].shape)[a + 1:])) for a in range(n)])
    i0 = (v - lo) @ passo
    desl = np.array([sum(passo[a] for a in range(n) if b >> a & 1) for b in range(2**n)])
    num, fora = np.zeros(n + 1, np.int64), 0

    def desce(b, mais, menos, buraco, l):
        """Cadeias que passam pelo conjunto b de eixos já andados."""
        nonlocal fora
        for t in range(b + 1, 2**n):
            if t & b == b:
                x = T[i0 + desl[t]]
                p, m, z = mais | (x > 0), menos | (x < 0), buraco | (x == 0)
                num[l + 1] += np.sum(p & m & ~z)
                fora += int(np.sum(p & m & z))
                desce(t, p, m, z, l + 1)

    x = T[i0]
    desce(0, x > 0, x < 0, x == 0, 0)
    return num[1:], fora


def superficie_dual(v, s):
    T, lo = tabela(v, s)
    Q = []
    for a in range(v.shape[1]):
        i = np.argwhere(np.take(T, range(T.shape[a] - 1), a) * np.take(T, range(1, T.shape[a]), a) == -1)
        q = 2 * i + 1
        q[:, a] += 1
        Q.append(q)
    return np.concatenate(Q)


@njit
def _posto(F, q, limpa):
    """Redução módulo 2 das colunas F (índices de faces, uma linha por coluna), com q faces.
    Devolve o posto e as faces que são pivôs. Pula as colunas marcadas em limpa."""
    dono = np.full(q, -1, np.int64)
    ini = np.zeros(len(F), np.int64)
    tam = np.zeros(len(F), np.int64)
    guarda = np.empty(1 << 20, np.int64)
    fim, posto = 0, 0
    marca = np.zeros(q, np.bool_)
    for c in range(len(F)):
        if limpa[c]:
            continue
        pilha = [-int(f) for f in F[c]]
        for f in F[c]:
            marca[f] = not marca[f]
        # fila de prioridade: o maior índice primeiro
        pilha.sort()
        while pilha:
            f = -pilha[0]
            if not marca[f]:
                _tira(pilha)
                continue
            d = dono[f]
            if d < 0:
                break
            for z in range(ini[d], ini[d] + tam[d]):
                g = guarda[z]
                if marca[g]:
                    marca[g] = False
                else:
                    marca[g] = True
                    _poe(pilha, -g)
        if pilha:
            p = -pilha[0]
            dono[p] = c
            posto += 1
            ini[c] = fim
            for u in pilha:
                if marca[-u]:
                    marca[-u] = False
                    if fim == len(guarda):
                        nova = np.empty(2 * len(guarda), np.int64)
                        nova[:fim] = guarda
                        guarda = nova
                    guarda[fim] = -u
                    fim += 1
            tam[c] = fim - ini[c]
    return posto, dono >= 0


@njit
def _poe(p, x):
    p.append(x)
    i = len(p) - 1
    while i > 0:
        a = (i - 1) // 2
        if p[a] <= p[i]:
            break
        p[a], p[i] = p[i], p[a]
        i = a


@njit
def _tira(p):
    x = p.pop()
    if len(p) == 0:
        return
    p[0] = x
    i, q = 0, len(p)
    while True:
        a = 2 * i + 1
        if a >= q:
            break
        if a + 1 < q and p[a + 1] < p[a]:
            a += 1
        if p[i] <= p[a]:
            break
        p[a], p[i] = p[i], p[a]
        i = a


def betti_cubos(Q):
    """Q: cubos de dimensão máxima, com coordenadas inteiras (ímpar = lado)."""
    n, N = Q.shape[1], int(Q.max()) + 2
    m = int((Q[0] % 2).sum())
    cel, num, L = np.unique(chaves(Q, 0, N)), [], []
    for d in range(m, 0, -1):
        num.append(len(cel))
        x = np.stack([(cel // N**(n - 1 - a)) % N for a in range(n)], 1)
        passo = np.array([N**(n - 1 - a) for a in range(n)])
        e = np.argsort(-(x % 2), axis=1, kind="stable")[:, :d]
        f = np.concatenate([cel[:, None] - passo[e], cel[:, None] + passo[e]], 1)
        u, i = np.unique(f, return_inverse=True)
        L.append((i.reshape(f.shape), len(u)))
        cel = u
    num.append(len(cel))
    postos, limpa = [0], np.zeros(num[0], bool)
    for i, q in L:
        r, limpa = _posto(i, q, limpa)
        postos.append(r)
    postos.append(0)
    # num e postos estão da dimensão m para a dimensão 0
    b = [num[a] - postos[a + 1] - postos[a] for a in range(m + 1)]
    return b[::-1], num[::-1]
