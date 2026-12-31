import numpy as np


def dimensao_distancias(D, K):
    """Dimensão estimada pelas distâncias aos K vizinhos
    mais próximos. Com K = 2, é o método TwoNN."""
    T = np.sort(D, axis=1)[:, 1:K + 1]
    inverso = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)
    return 1 / inverso.mean()
