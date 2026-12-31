import numpy as np


def correct(F, x, steps=2):
    """Gauss-Newton steps to the zeros of F, which
    returns values (q, k) and derivatives (q, k, n)."""
    for _ in range(steps):
        y, D = F(x)
        d = np.linalg.pinv(D) @ y[:, :, None]
        x = x - d[:, :, 0]
    return x
