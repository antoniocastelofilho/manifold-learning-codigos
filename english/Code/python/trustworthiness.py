import numpy as np


def trustworthiness(D, E, K):
    """Trustworthiness and continuity of a map. D and E:
    distances in the data and in the map; K < q/2."""
    q = len(D)
    r = np.argsort(np.argsort(D, axis=1), axis=1)
    s = np.argsort(np.argsort(E, axis=1), axis=1)
    c = 2 / (q * K * (2 * q - 3 * K - 1))
    intruders = np.sum((r - K)[(s <= K) & (r > K)])
    missed = np.sum((s - K)[(r <= K) & (s > K)])
    return 1 - c * intruders, 1 - c * missed
