import numpy as np


def resumo_distancias(D):
    """Variação relativa das distâncias e mediana da
    distância ao vizinho mais próximo sobre a média."""
    d = D[np.triu_indices(len(D), 1)]
    V = D + np.diag(np.full(len(D), np.inf))
    vizinho = np.median(V.min(axis=1))
    return d.std() / d.mean(), vizinho / d.mean()
