"""Partição da unidade adaptativa: divide o cubo quando há duas folhas ou erro grande."""
import numpy as np
from particao import ajusta, monomios


def cobertura(X, c, R, E):
    """Medida da caixa das projeções dos dados sobre a medida do suporte projetado."""
    U = (X - c) @ E[1:].T; m = U.shape[1]
    return np.prod(np.ptp(U, axis=0)) / ({1: 2, 2: np.pi}[m] * R**m)


def coef(n, g):
    return monomios(np.zeros((1, n - 1)), g).shape[1]


def parte(X, N, c, R, gmax=2, testes=True, limiar=0.8):
    """Função local, com o maior grau que os testes permitem."""
    i = np.linalg.norm(X - c, axis=1) < R
    if not testes:
        return ajusta(X, N, c, R, gmax)
    n = X.shape[1]; E = np.linalg.svd(N[i].mean(0)[None])[2]; g = gmax
    while g > 1 and (i.sum() < 2 * coef(n, g) or cobertura(X[i], c, R, E) < limiar):
        g -= 1
    if i.sum() < 2 * coef(n, g):
        d = np.linalg.norm(X - c, axis=1); R0 = np.sort(d)[2 * coef(n, 1)] * 1.01
        a = ajusta(X, N, c, max(R0, R), 1)
        return (c, R) + a[2:4] + (a[4] * np.r_[1, np.full(n - 1, R / max(R0, R))],) + a[5:]
    return ajusta(X, N, c, R, g)


def erro(X, P):
    c, R, p, E, a, g = P; i = np.linalg.norm(X - c, axis=1) < R; Y = (X[i] - p) @ E.T
    return np.sqrt(np.mean((Y[:, 0] - monomios(Y[:, 1:] / R, g) @ a)**2))


def arvore(X, N, c, h, tol, nivel, gmax=2):
    """Lista de partes. Cubo de centro c e lado h; suporte de raio 0,75 raiz(n) h."""
    n = X.shape[1]
    if not np.any(np.all(np.abs(X - c) <= h / 2, axis=1)):
        return []
    R = 0.75 * np.sqrt(n) * h; i = np.linalg.norm(X - c, axis=1) < R; P = None
    folhas = np.min(N[i] @ N[i].T) < 0
    if not folhas or nivel == 0:
        P = parte(X, N, c, R, gmax)
    if nivel == 0 or (P is not None and erro(X, P) <= tol):
        return [P]
    s = np.stack(np.meshgrid(*[[-0.25, 0.25]] * n), -1).reshape(-1, n) * h
    return [Q for e in s for Q in arvore(X, N, c + e, h / 2, tol, nivel - 1, gmax)]
