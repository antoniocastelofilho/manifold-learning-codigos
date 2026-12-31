import numpy as np


def imagens_rotacao(ang, p=32, borda=0.05):
    """Imagens p x p de uma letra L girada dos ângulos ang,
    em radianos, uma por linha. Os tons vão de 0 a 1."""
    s = (np.arange(p) - (p - 1) / 2) / (p / 2)
    x, y = np.meshgrid(s, -s)
    degrau = lambda u: 0.5 * (1 + np.tanh(u / borda))
    faixa = lambda u, a, b: degrau(u - a) * degrau(b - u)
    X = np.empty((len(ang), p * p))
    for i, t in enumerate(ang):
        u = np.cos(t) * x + np.sin(t) * y
        v = -np.sin(t) * x + np.cos(t) * y
        haste = faixa(u, -0.35, -0.05) * faixa(v, -0.6, 0.6)
        pe = faixa(u, -0.35, 0.45) * faixa(v, -0.6, -0.3)
        X[i] = np.maximum(haste, pe).ravel()
    return X
