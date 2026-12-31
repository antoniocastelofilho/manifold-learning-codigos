import numpy as np


def laplaciano(W, d, alfa=0):
    """Autovetores do passeio ao acaso com pesos W, sem o
    constante, e autovalores. alfa=1 corrige a densidade."""
    g = W.sum(axis=1)**alfa
    W = W / g[:, None] / g
    r = np.sqrt(W.sum(axis=1))
    lam, V = np.linalg.eigh(W / r[:, None] / r)
    lam, V = lam[::-1], V[:, ::-1]
    psi = V / V[:, :1]
    return psi[:, 1:d + 1], lam[1:d + 1]
