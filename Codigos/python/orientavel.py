import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def orientavel(T):
    """Uma superfície conexa é orientável se o seu recobrimento duplo tem duas partes."""
    n = len(T)
    a = np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]]
    s = a[:, 0] < a[:, 1]
    o = np.lexsort(np.sort(a, 1).T)
    i, j = o[::2], o[1::2]
    t = np.tile(np.arange(n), 3)
    igual = s[i] != s[j]   # sentidos opostos na aresta: orientações coerentes
    u, v = t[i], t[j]
    I = np.r_[u, u + n]
    J = np.r_[np.where(igual, v, v + n), np.where(igual, v + n, v)]
    return connected_components(coo_matrix((np.ones(len(I)), (I, J)), shape=(2 * n,) * 2), directed=False)[0] == 2
