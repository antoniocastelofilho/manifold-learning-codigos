import numpy as np
from codimensao import F, concordancia, gira, leva
from codimensao import sincroniza, sobrepostos
from malha import Malha
from paralelo import monta_lote


def roteiro(X, d, m, h):
    """Da tabela X ao complexo: d coordenadas da PCA,
    variedade de dimensão m, cubos de lado h."""
    mu = X.mean(axis=0)
    V = np.linalg.svd(X - mu, full_matrices=False)[2]
    Z = (X - mu) @ V[:d].T
    P = monta_lote(Z, m, h)
    E = sobrepostos(P)[0]
    P = gira(P, sincroniza(P, E)[0])
    ruim = np.mean(concordancia(P, E) < 0)
    z, r = leva(P, Z[:30])
    malha = Malha(lambda x: F(P, x), d, d - m, h / 2)
    C = malha.percorre(z[r < 1e-6][:5])
    return C, Z, ruim
