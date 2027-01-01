"""Continuação na triangulação de Kuhn, com operações em blocos.

    M = Malha(F, n, k, h)     F recebe os pontos (q, n) e devolve (q, k), com nan fora do domínio
    C = M.percorre(x)         complexo dos zeros da interpolante, a partir dos pontos x
C["P"]: vértices; C["celulas"][j]: pares (célula, face) para as células de dimensão j;
C["num"]: quantas há em cada dimensão. Com secao=True, F devolve (q, n + n*n): o vetor
Pi V e a projeção Pi do capítulo 7, e cada simplexo escolhe a sua própria base."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree


def tipos(n, l):
    """Listas de l conjuntos disjuntos e não vazios de eixos, como máscaras de bits."""
    if l == 0:
        return [()]
    return [t + (s,) for t in tipos(n, l - 1) for s in range(1, 2**n) if all(s & u == 0 for u in t)]


class Malha:
    def __init__(self, F, n, k, h, secao=False, origem=0.3819):
        self.F, self.n, self.k, self.h, self.secao = F, n, k, h, secao
        self.bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        self.T = [tipos(n, l) for l in range(n + 1)]
        self.I = [{t: i for i, t in enumerate(T)} for T in self.T]
        self.N = N = min(1000, int((4e18 / max(map(len, self.T)))**(1 / n)))
        self.chave = N**np.arange(n)[::-1]
        self.vk, self.vv = np.zeros(0, np.int64), None
        self.tab = {}
        # desloca a malha, para que os dados simétricos não caiam nos seus vértices
        self.o = origem * h * np.sqrt(np.arange(2, n + 2))

    # um simplexo é (número do primeiro vértice) * (número de tipos) + tipo
    def codigo(self, v, t, l):
        return ((v + self.N // 2) @ self.chave) * len(self.T[l]) + t

    def abre(self, c, l):
        a, t = np.divmod(c, len(self.T[l]))
        v = np.stack([(a // z) % self.N for z in self.chave], 1) - self.N // 2
        return v, t

    def tabela(self, l, sobe):
        """Para cada tipo de dimensão l, as faces (sobe=False) ou os simplexos acima."""
        if (l, sobe) in self.tab:
            return self.tab[l, sobe]
        L = []
        for t in self.T[l]:
            if sobe:
                r = [(0, t[:i] + (s, b & ~s) + t[i + 1:]) for i, b in enumerate(t) for s in range(1, b) if s & ~b == 0]
                livre = (2**self.n - 1) & ~sum(t)
                for s in range(1, 2**self.n):
                    if s & ~livre == 0:
                        r += [(-s, (s,) + t), (0, t + (s,))]
            else:
                r = [(t[0], t[1:])] + [(0, t[:i] + (t[i] | t[i + 1],) + t[i + 2:]) for i in range(l - 1)] + [(0, t[:-1])]
            L.append(r)
        d = l + 1 if sobe else l - 1
        ini = np.r_[0, np.cumsum([len(r) for r in L])]
        des = np.array([np.sign(a) * self.bits[abs(a)] for r in L for a, _ in r]).reshape(-1, self.n)
        self.tab[l, sobe] = ini, des, np.array([self.I[d][b] for r in L for _, b in r])
        return self.tab[l, sobe]

    def vizinhos(self, c, l, sobe):
        """Faces, ou simplexos acima, de cada c: índices em c e códigos."""
        ini, des, tp = self.tabela(l, sobe)
        v, t = self.abre(c, l)
        q = ini[t + 1] - ini[t]
        i = np.repeat(np.arange(len(c)), q)
        j = np.arange(len(i)) - np.repeat(np.cumsum(q) - q, q) + ini[t][i]
        return i, self.codigo(v[i] + des[j], tp[j], l + 1 if sobe else l - 1)

    def vertices(self, c, l):
        v, t = self.abre(c, l)
        inc = np.zeros((len(self.T[l]), l + 1, self.n), int)
        for a, b in enumerate(self.T[l]):
            for i, s in enumerate(b):
                inc[a, i + 1] = inc[a, i] + self.bits[s]
        return v[:, None] + inc[t]

    def valores(self, V):
        """F nos vértices, calculada uma só vez em cada um."""
        c = (V.reshape(-1, self.n) + self.N // 2) @ self.chave
        u = np.unique(c)
        novo = u[~np.isin(u, self.vk)]
        if len(novo):
            x = self.abre(novo, 0)[0] * self.h + self.o
            y = np.concatenate([self.F(x[a:a + 20000]) for a in range(0, len(x), 20000)])
            k, y = np.r_[self.vk, novo], y if self.vv is None else np.r_[self.vv, y]
            o = np.argsort(k)
            self.vk, self.vv = k[o], y[o]
        return self.vv[np.searchsorted(self.vk, c)].reshape(V.shape[:2] + (-1,))

    def baricentricas(self, y):
        """Zero da interpolante no plano de cada simplexo; -1 se o sistema é singular."""
        A = np.concatenate([np.ones(y.shape[:2] + (1,)), y], 2).transpose(0, 2, 1)
        ruim = np.abs(np.linalg.det(A)) <= 1e-12 * np.prod(np.linalg.norm(A, axis=2), axis=1)
        A[ruim] = np.eye(self.k + 1)
        b = np.zeros((len(A), self.k + 1, 1))
        b[:, 0] = 1
        lam = np.linalg.solve(A, b)[:, :, 0]
        lam[ruim] = -1
        return lam

    def zeros_da_secao(self, v, Pi, passos=8):
        """Zero de P(x) V_h(x), em que P(x) projeta nas k direções principais da
        interpolante de Pi em x. A base usada depende só do ponto x, e por isso dois
        simplexos vizinhos concordam sobre a face comum."""
        lam = np.full(v.shape[:2], 1 / (self.k + 1))
        resta = np.arange(len(v))
        for _ in range(passos):
            c = np.clip(lam[resta], 0, None)
            c /= np.maximum(c.sum(1), 1e-300)[:, None]
            c[c.sum(1) < 0.5] = 1 / (self.k + 1)
            M = np.einsum("ev,evq->eq", c, Pi[resta]).reshape(-1, self.n, self.n)
            U = np.linalg.eigh(M)[1][:, :, -self.k:]
            novo = self.baricentricas(np.einsum("evn,enk->evk", v[resta], U))
            muda = np.abs(novo - lam[resta]).max(1) > 1e-10
            lam[resta] = novo
            # longe do simplexo não é preciso continuar
            resta = resta[muda & (novo.min(1) > -0.5)]
            if len(resta) == 0:
                break
        # a curva pode entrar e sair pela mesma face: são dois zeros,
        # e a iteração acha no máximo um. Procuramos todos, e um número par conta como nenhum
        perto = np.where(lam.min(1) > -3)[0]
        if len(perto):
            lam[perto] = self.paridade(v[perto], Pi[perto], lam[perto])
        return lam

    def paridade(self, v, Pi, lam, passos=12):
        k, n = self.k, self.n
        Pi = Pi.reshape(-1, k + 1, n, n)
        U = np.linalg.eigh(Pi.mean(1))[1][:, :, -k:]

        def G(a):  # a projeção em E(x), escrita na base do centro
            A = np.linalg.eigh(np.einsum("ev,evij->eij", a, Pi))[1][:, :, -k:]
            return np.einsum("eik,eij,ej->ek", U, A @ A.transpose(0, 2, 1), np.einsum("ev,evn->en", a, v))

        I = np.eye(k + 1)
        inicios = [lam] + [np.tile(0.8 * I[i] + 0.2 / (k + 1), (len(v), 1)) for i in range(k + 1)]
        inicios += [np.tile(0.5 * I[i] + 0.5 * I[j], (len(v), 1)) for i, j in combinations(range(k + 1), 2)]
        zeros, bons = [], []
        for a in inicios:
            a = np.clip(a, 0, None)
            a = a / a.sum(1, keepdims=True)
            for _ in range(passos):
                g = G(a)
                J = np.stack([(G(a + 1e-6 * (I[i] - I[0])) - g) / 1e-6 for i in range(1, k + 1)], 2)
                J[np.abs(np.linalg.det(J)) < 1e-14] = np.eye(k)
                d = -np.linalg.solve(J, g[:, :, None])[:, :, 0]
                d /= np.maximum(1, np.abs(d).max(1, keepdims=True) / 0.5)
                a = a + np.c_[-d.sum(1), d]
            zeros.append(a)
            bons.append((np.abs(d).max(1) < 1e-7) & (a.min(1) >= 0))
        fim, conta = np.full_like(lam, -1), np.zeros(len(v), int)
        for i, (a, b) in enumerate(zip(zeros, bons)):
            for a2, b2 in zip(zeros[:i], bons[:i]):
                b = b & ~(b2 & (np.abs(a - a2).max(1) < 1e-6))
            fim[b & (conta == 0)] = a[b & (conta == 0)]
            conta += b
        fim[conta % 2 == 0] = -1
        return fim

    def testa(self, c):
        """Quais simplexos de dimensão k contêm um zero da interpolante, e onde."""
        if len(c) > 200000:
            r = [self.testa(c[a:a + 200000]) for a in range(0, len(c), 200000)]
            return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
        V = self.vertices(c, self.k)
        y = self.valores(V)
        ok = np.isfinite(y).all((1, 2))
        x = np.full((len(c), self.n), np.nan)
        y, V = y[ok], V[ok]
        if len(y) == 0:
            return ok, x
        if self.secao:
            lam = self.zeros_da_secao(y[:, :, :self.n], y[:, :, self.n:])
        else:
            lam = self.baricentricas(y)
        x[ok] = np.where(lam.min(1, keepdims=True) >= 0, np.einsum("ev,evn->en", lam, V) * self.h + self.o, np.nan)
        return np.isfinite(x[:, 0]), x

    def inicio(self, x):
        """Simplexos com zeros nos cubos dos pontos x ou, se não há, nos cubos em volta."""
        g = np.stack(np.meshgrid(*[[0, -1, 1]] * self.n), -1).reshape(-1, self.n)
        g = g[np.argsort(np.abs(g).sum(1), kind="stable")]
        c0, t, L = np.floor((x - self.o) / self.h).astype(int), np.arange(len(self.T[self.k])), []
        for v in c0:
            for d in g:
                c = self.codigo(np.tile(v + d, (len(t), 1)), t, self.k)
                c = c[self.testa(c)[0]]
                if len(c):
                    L.append(c)
                    break
        return np.concatenate(L)

    def percorre(self, x):
        k, m = self.k, self.n - self.k
        frente = np.unique(self.inicio(np.atleast_2d(x)))
        vistos, acima, achados = frente, np.zeros(0, np.int64), [frente]
        while len(frente):
            c = np.unique(self.vizinhos(frente, k, True)[1])
            c = c[~np.isin(c, acima)]
            acima = np.r_[acima, c]
            t = np.unique(self.vizinhos(c, k + 1, False)[1])
            t = t[~np.isin(t, vistos)]
            vistos = np.r_[vistos, t]
            frente = t[self.testa(t)[0]] if len(t) else t
            achados.append(frente)
        S = np.unique(np.concatenate(achados))
        self.testados = len(vistos)
        P, cel, num = self.testa(S)[1], [], [len(S)]
        for l in range(k, k + m):
            c = np.unique(self.vizinhos(S, l, True)[1])
            bom = np.isfinite(self.valores(self.vertices(c, l + 1))).all((1, 2))
            c = c[bom]
            i, f = self.vizinhos(c, l + 1, False)
            p = np.searchsorted(S, f)
            b = S[np.minimum(p, len(S) - 1)] == f
            cel.append(np.c_[i[b], p[b]])
            S = c
            num.append(len(S))
        return dict(P=P, celulas=[None] + cel, num=num)


def euler(C):
    return sum((-1)**j * a for j, a in enumerate(C["num"]))


def bordo(C):
    """Número de arestas com um número de extremos diferente de 2, e de células de
    dimensão m-1 que não estão em exatamente duas de dimensão m."""
    m = len(C["num"]) - 1
    a = np.bincount(C["celulas"][1][:, 0], minlength=C["num"][1])
    b = np.bincount(C["celulas"][m][:, 1], minlength=C["num"][m - 1])
    return int(np.sum(a != 2)), int(np.sum(b != 2))


def arestas(C):
    """Os dois vértices de cada aresta."""
    e = C["celulas"][1]
    o = e[np.argsort(e[:, 0], kind="stable")]
    a = np.bincount(o[:, 0], minlength=C["num"][1])
    r = o[a[o[:, 0]] == 2]
    A = np.full((C["num"][1], 2), -1)
    A[r[::2, 0], 0], A[r[::2, 0], 1] = r[::2, 1], r[1::2, 1]
    return A


def triangulos(C):
    """Divide cada polígono (m = 2) em triângulos com o centro: (q, 3, n), e o polígono de cada um."""
    A, f = arestas(C), C["celulas"][2]
    f = f[A[f[:, 1], 0] >= 0]
    X = C["P"][A[f[:, 1]]]
    n = np.bincount(f[:, 0], minlength=C["num"][2])
    G = np.stack([np.bincount(f[:, 0], X[:, :, j].mean(1), C["num"][2]) for j in range(X.shape[2])], 1) / np.maximum(n, 1)[:, None]
    return np.concatenate([X, G[f[:, 0]][:, None]], 1), f[:, 0]


def area(T):
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    return np.sqrt(np.maximum(np.sum(a * a, 1) * np.sum(b * b, 1) - np.sum(a * b, 1)**2, 0)) / 2


def no_triangulo(x, T):
    """Ponto de cada triângulo de R^n mais próximo de x (linha a linha): coordenadas baricêntricas."""
    a, b, c = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], x - T[:, 0]
    aa, bb, ab, ac, bc = [np.sum(p * q, 1) for p, q in ((a, a), (b, b), (a, b), (a, c), (b, c))]
    D = np.maximum(aa * bb - ab**2, 1e-300)
    s, t = (bb * ac - ab * bc) / D, (aa * bc - ab * ac) / D
    L = np.stack([1 - s - t, s, t], 1)
    melhor = np.where((L.min(1) >= 0), 0.0, np.inf)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = T[:, j] - T[:, i]
        u = np.clip(np.sum((x - T[:, i]) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-300), 0, 1)
        r = np.sum((x - T[:, i] - u[:, None] * d)**2, 1)
        k = r < melhor
        melhor[k] = r[k]
        L[k] = 0
        L[k, i], L[k, j] = 1 - u[k], u[k]
    return L


def projeta(x, T, K=24):
    """Projeta os pontos x na superfície: ponto, triângulo e coordenadas baricêntricas."""
    i = cKDTree(T.mean(1)).query(x, min(K, len(T)))[1]
    q, K = i.shape
    L = no_triangulo(np.repeat(x, K, 0), T[i.ravel()])
    y = np.einsum("ev,evn->en", L, T[i.ravel()]).reshape(q, K, -1)
    j = np.argmin(np.sum((y - x[:, None])**2, 2), 1)
    r = np.arange(q)
    return y[r, j], i[r, j], L.reshape(q, K, 3)[r, j]


def recorta(C, bom):
    """Parte do complexo cujos vértices satisfazem bom."""
    P, num, cel, g = C["P"][bom], [int(bom.sum())], [None], np.asarray(bom)
    for j in range(1, len(C["num"])):
        c = C["celulas"][j]
        ok = np.ones(C["num"][j], bool)
        ok[c[~g[c[:, 1]], 0]] = False
        novo, velho = np.cumsum(ok) - 1, np.cumsum(g) - 1
        c = c[ok[c[:, 0]]]
        cel.append(np.c_[novo[c[:, 0]], velho[c[:, 1]]])
        num.append(int(ok.sum()))
        g = ok
    return dict(P=P, celulas=cel, num=num)


def curvas_do_bordo(C):
    """Quantas curvas fechadas formam o bordo de um complexo com m = 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = arestas(C)[np.bincount(C["celulas"][2][:, 1], minlength=C["num"][1]) == 1]
    if len(A) == 0:
        return 0
    v, i = np.unique(A, return_inverse=True)
    i = i.reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(A)), i.T), shape=(len(v),) * 2), directed=False)[0]


def componentes(C):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = arestas(C)
    A = A[A[:, 0] >= 0]
    return connected_components(coo_matrix((np.ones(len(A)), A.T), shape=(len(C["P"]),) * 2), directed=False)[0]
