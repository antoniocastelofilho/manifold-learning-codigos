import numpy as np


def embaralha(X, rng):
    """Embaralha cada coluna de X em separado, com o
    gerador rng do NumPy."""
    colunas = [rng.permutation(c) for c in X.T]
    return np.column_stack(colunas)
