import numpy as np


def pca_nucleo(N, d):
    """As d primeiras coordenadas da PCA com núcleo.
    N é a matriz dos valores do núcleo entre os dados."""
    B = N - N.mean(axis=0)
    B = B - B.mean(axis=1, keepdims=True)
    mu, W = np.linalg.eigh((B + B.T) / 2)
    mu, W = mu[::-1], W[:, ::-1]
    return W[:, :d] * np.sqrt(np.maximum(mu[:d], 0)), mu
