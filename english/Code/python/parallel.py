"""Chapter 7 in blocks and in several processes, for many supports.

    P = build_batch(X, m, h, processes)   like codimension.build, with batch.fit_batch
    align_levels(P)                       aligns the bases, one level of the tree at a time
    F_blocks(P, x, processes)             codimension.F in blocks"""
import multiprocessing as mp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree
import codimension
from batch import fit_batch

data = {}      # what the child processes read, without a copy


def split(f, q, block, processes):
    B = [(a, min(a + block, q)) for a in range(0, q, block)]
    if processes == 1:
        return [f(b) for b in B]
    with mp.get_context("fork").Pool(processes) as pool:
        return pool.map(f, B, chunksize=1)


def _fit(b):
    d = data
    return fit_batch(d["X"], d["c"][b[0]:b[1]], d["R"], d["m"])


def build_batch(X, m, h, processes=1, factor=0.75, minimum=None, block=2000):
    """Supports on the cubes with data. Those with fewer than `minimum` points in the ball are removed."""
    n = X.shape[1]
    c = (np.unique(np.floor(X / h).astype(int), axis=0) + 0.5) * h
    R = factor * np.sqrt(n) * h
    q = cKDTree(X).query_ball_point(c, R, return_length=True)
    c = c[q >= (minimum or 2 * m + 2)]
    data.update(X=X, c=c, R=R, m=m)
    p, T, N, a = (np.concatenate(z) for z in zip(*split(_fit, len(c), block, processes)))
    return dict(c=c, R=R, p=p, T=T, N=N, a=a, m=m, h=h)


def align_levels(P):
    """Alignment along a breadth-first search tree: each basis follows only that of its parent,
    and all those of the same level are treated together."""
    q = len(P["c"])
    E = cKDTree(P["c"]).query_pairs(1.8 * P["h"], output_type="ndarray")
    G = coo_matrix((np.ones(len(E)), E.T), shape=(q, q)).tocsr()
    nc, r = connected_components(G, directed=False)
    O = np.tile(np.eye(P["N"].shape[2]), (q, 1, 1))
    levels = 0
    for root in np.unique(r, return_index=True)[1]:
        order, parent = breadth_first_order(G, root, directed=False)
        level = np.zeros(q, int)
        for i in order[1:]:
            level[i] = level[parent[i]] + 1
        o = order[1:]
        for l in range(1, level[order].max() + 1):
            i = o[level[o] == l]
            S = np.einsum("eai,eaj,ejk->eik", P["N"][i], P["N"][parent[i]], O[parent[i]])
            U, _, V = np.linalg.svd(S)
            O[i] = U @ V
        levels = max(levels, level[order].max())
    return codimension.rotate(P, O), levels, nc


def _F(b):
    P, x = data["P"], data["x"][b[0]:b[1]]
    y = codimension.F(P, x)
    r = np.nonzero(np.isnan(y[:, 0]))[0]
    if data["extend"] and len(r):
        # outside the supports, use the local function of the nearest support
        y[r] = codimension.local_values(P, x, r, cKDTree(P["c"]).query(x[r])[1])[0]
    return y


def F_blocks(P, x, processes=1, block=2000, extend=False):
    data.update(P=P, x=x, extend=extend)
    return np.concatenate(split(_F, len(x), block, processes))
