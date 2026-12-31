import numpy as np


def dimensao_pca(X, D, K, dados=None):
    """Posição do maior salto no espectro da PCA dos K
    vizinhos de cada dado, ou só dos índices em dados."""
    if dados is None:
        dados = range(len(X))
    m = []
    for i in dados:
        Y = X[np.argsort(D[i])[:K + 1]]
        s = np.linalg.svd(Y - Y.mean(axis=0),
                          compute_uv=False)
        s = s[:min(K, 15)] + 1e-12
        m.append(np.argmax(s[:-1] / s[1:]) + 1)
    return np.array(m)
