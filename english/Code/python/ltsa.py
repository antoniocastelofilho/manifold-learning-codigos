import numpy as np


def ltsa_matrix(X, D, K, d):
    """Matrix of the local tangent space alignment (LTSA)."""
    q = len(X)
    M = np.zeros((q, q))
    for i in range(q):
        J = np.argsort(D[i])[:K + 1]
        Y = X[J] - X[J].mean(axis=0)
        U = np.linalg.svd(Y, full_matrices=False)[0][:, :d]
        H = np.column_stack([np.full(K + 1, (K + 1)**-0.5), U])
        M[np.ix_(J, J)] += np.eye(K + 1) - H @ H.T
    return M
