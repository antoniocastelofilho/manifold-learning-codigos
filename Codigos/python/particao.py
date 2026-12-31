import numpy as np


def monomios(U, g):
    """Monômios de grau até g em uma ou duas variáveis."""
    if U.shape[1] == 1:
        return np.hstack([U**a for a in range(g + 1)])
    u, v = U.T
    P = [u**a * v**(s - a) for s in range(g + 1)
         for a in range(s + 1)]
    return np.stack(P, axis=1)


def peso(t):
    """B-spline quadrática: vale 0 a partir de t = 1."""
    return np.where(t < 1 / 3, 0.75 - (1.5 * t)**2,
                    0.5 * (1.5 * np.maximum(1 - t, 0))**2)


def ajusta(X, N, c, R, g):
    """Altura polinomial de grau g sobre um plano, com os
    dados da bola de centro c e raio R."""
    t = np.linalg.norm(X - c, axis=1) / R
    X, N, w = X[t < 1], N[t < 1], peso(t[t < 1])
    p = w @ X / w.sum()
    E = np.linalg.svd((w @ N)[None])[2]
    E[0] *= np.sign(E[0] @ (w @ N))
    Y = (X - p) @ E.T
    B, r = monomios(Y[:, 1:] / R, g), np.sqrt(w)
    a = np.linalg.lstsq(B * r[:, None], Y[:, 0] * r,
                        rcond=None)[0]
    return c, R, p, E, a, g


def avalia(partes, x):
    """F(x): média ponderada das funções locais."""
    s, t = np.zeros(len(x)), np.zeros(len(x))
    for c, R, p, E, a, g in partes:
        d = np.linalg.norm(x - c, axis=1) / R
        i = np.nonzero(d < 1)[0]
        Y, w = (x[i] - p) @ E.T, peso(d[i])
        z = monomios(Y[:, 1:] / R, g) @ a
        s[i] += w * (Y[:, 0] - z)
        t[i] += w
    return s / np.where(t > 0, t, np.nan)
