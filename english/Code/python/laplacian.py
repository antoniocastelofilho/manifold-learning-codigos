import numpy as np


def laplacian(W, d, alpha=0):
    """Eigenvectors of the random walk with weights W, but
    the constant one; alpha=1 corrects the density."""
    g = W.sum(axis=1)**alpha
    W = W / g[:, None] / g
    r = np.sqrt(W.sum(axis=1))
    lam, V = np.linalg.eigh(W / r[:, None] / r)
    lam, V = lam[::-1], V[:, ::-1]
    psi = V / V[:, :1]
    return psi[:, 1:d + 1], lam[1:d + 1]
