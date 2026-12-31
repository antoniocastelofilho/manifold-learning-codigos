import numpy as np


def confianca(D, E, K):
    """Confiabilidade e continuidade de um mapa. D e E:
    distâncias nos dados e no mapa; K < q/2 vizinhos."""
    q = len(D)
    r = np.argsort(np.argsort(D, axis=1), axis=1)
    s = np.argsort(np.argsort(E, axis=1), axis=1)
    c = 2 / (q * K * (2 * q - 3 * K - 1))
    falsos = np.sum((r - K)[(s <= K) & (r > K)])
    perdidos = np.sum((s - K)[(r <= K) & (s > K)])
    return 1 - c * falsos, 1 - c * perdidos
