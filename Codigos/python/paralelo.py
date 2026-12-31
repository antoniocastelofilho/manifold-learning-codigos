"""O capítulo 7 em blocos e em vários processos, para muitos suportes.

    P = monta_lote(X, m, h, processos)   como codimensao.monta, com lote.ajusta_lote
    alinha_niveis(P)                     alinha as bases, um nível da árvore de cada vez
    F_blocos(P, x, processos)            codimensao.F em blocos"""
import multiprocessing as mp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree
import codimensao
from lote import ajusta_lote

dados = {}      # o que os processos filhos leem, sem cópia


def reparte(f, q, bloco, processos):
    B = [(a, min(a + bloco, q)) for a in range(0, q, bloco)]
    if processos == 1:
        return [f(b) for b in B]
    with mp.get_context("fork").Pool(processos) as pool:
        return pool.map(f, B, chunksize=1)


def _ajusta(b):
    d = dados
    return ajusta_lote(d["X"], d["c"][b[0]:b[1]], d["R"], d["m"])


def monta_lote(X, m, h, processos=1, fator=0.75, minimo=None, bloco=2000):
    """Suportes nos cubos com dados. Os que têm menos de `minimo` dados na bola são retirados."""
    n = X.shape[1]
    c = (np.unique(np.floor(X / h).astype(int), axis=0) + 0.5) * h
    R = fator * np.sqrt(n) * h
    q = cKDTree(X).query_ball_point(c, R, return_length=True)
    c = c[q >= (minimo or 2 * m + 2)]
    dados.update(X=X, c=c, R=R, m=m)
    p, T, N, a = (np.concatenate(z) for z in zip(*reparte(_ajusta, len(c), bloco, processos)))
    return dict(c=c, R=R, p=p, T=T, N=N, a=a, m=m, h=h)


def alinha_niveis(P):
    """Alinhamento em uma árvore de busca em largura: cada base segue só a do seu pai,
    e todas as de um mesmo nível são tratadas juntas."""
    q = len(P["c"])
    E = cKDTree(P["c"]).query_pairs(1.8 * P["h"], output_type="ndarray")
    G = coo_matrix((np.ones(len(E)), E.T), shape=(q, q)).tocsr()
    nc, r = connected_components(G, directed=False)
    O = np.tile(np.eye(P["N"].shape[2]), (q, 1, 1))
    niveis = 0
    for raiz in np.unique(r, return_index=True)[1]:
        ordem, pai = breadth_first_order(G, raiz, directed=False)
        nivel = np.zeros(q, int)
        for i in ordem[1:]:
            nivel[i] = nivel[pai[i]] + 1
        o = ordem[1:]
        for l in range(1, nivel[ordem].max() + 1):
            i = o[nivel[o] == l]
            S = np.einsum("eai,eaj,ejk->eik", P["N"][i], P["N"][pai[i]], O[pai[i]])
            U, _, V = np.linalg.svd(S)
            O[i] = U @ V
        niveis = max(niveis, nivel[ordem].max())
    return codimensao.gira(P, O), niveis, nc


def _F(b):
    P, x = dados["P"], dados["x"][b[0]:b[1]]
    y = codimensao.F(P, x)
    r = np.nonzero(np.isnan(y[:, 0]))[0]
    if dados["estende"] and len(r):
        # fora dos suportes, vale a função local do suporte mais próximo
        y[r] = codimensao.locais(P, x, r, cKDTree(P["c"]).query(x[r])[1])[0]
    return y


def F_blocos(P, x, processos=1, bloco=2000, estende=False):
    dados.update(P=P, x=x, estende=estende)
    return np.concatenate(reparte(_F, len(x), bloco, processos))
