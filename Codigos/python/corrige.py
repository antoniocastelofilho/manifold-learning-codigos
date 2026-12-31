import numpy as np


def corrige(F, x, passos=2):
    """Passos de Gauss-Newton para os zeros de F, que
    devolve os valores (q, k) e as derivadas (q, k, n)."""
    for _ in range(passos):
        y, D = F(x)
        d = np.linalg.pinv(D) @ y[:, :, None]
        x = x - d[:, :, 0]
    return x
