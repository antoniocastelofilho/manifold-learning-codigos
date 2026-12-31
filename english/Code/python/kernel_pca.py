import numpy as np


def kernel_pca(N, d):
    """The first d coordinates of kernel PCA. N is the
    matrix of the kernel values between the data."""
    B = N - N.mean(axis=0)
    B = B - B.mean(axis=1, keepdims=True)
    mu, W = np.linalg.eigh((B + B.T) / 2)
    mu, W = mu[::-1], W[:, ::-1]
    return W[:, :d] * np.sqrt(np.maximum(mu[:d], 0)), mu
