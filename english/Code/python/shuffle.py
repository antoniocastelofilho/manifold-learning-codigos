import numpy as np


def shuffle(X, rng):
    """Shuffles each column of X separately, with the
    NumPy generator rng."""
    columns = [rng.permutation(c) for c in X.T]
    return np.column_stack(columns)
