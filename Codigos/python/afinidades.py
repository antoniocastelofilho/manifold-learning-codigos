import numpy as np


def afinidades(D, perp):
    """Probabilidades do t-SNE: em cada linha, a largura
    é achada por bisseção; perp é a perplexidade."""
    q = len(D)
    P = np.zeros((q, q))
    for i in range(q):
        a, b = 0.0, np.inf
        t = 1 / np.median(D[i])**2
        d = np.delete(D[i]**2, i)
        for _ in range(60):
            p = np.exp(-t * (d - d.min()))
            p /= p.sum()
            H = -np.sum(p * np.log(p + 1e-300))
            if H > np.log(perp):
                a, t = t, min(2 * t, (t + b) / 2)
            else:
                b, t = t, (a + t) / 2
        P[i, np.arange(q) != i] = p
    return (P + P.T) / (2 * q)
