import numpy as np


def pca(X, d):
    """Média, d direções principais (nas linhas),
    coordenadas dos dados e valores singulares."""
    media = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - media,
                            full_matrices=False)
    return media, Vt[:d], U[:, :d] * s[:d], s
