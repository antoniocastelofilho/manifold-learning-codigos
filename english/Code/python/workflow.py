import numpy as np
from codimension import F, agreement, rotate, to_zeros
from codimension import synchronize, overlapping
from mesh import Mesh
from parallel import build_batch


def workflow(X, d, m, h):
    """From the table X to the complex: d PCA coordinates,
    manifold of dimension m, cubes of side h."""
    mu = X.mean(axis=0)
    V = np.linalg.svd(X - mu, full_matrices=False)[2]
    Z = (X - mu) @ V[:d].T
    P = build_batch(Z, m, h)
    E = overlapping(P)[0]
    P = rotate(P, synchronize(P, E)[0])
    bad = np.mean(agreement(P, E) < 0)
    z, r = to_zeros(P, Z[:30])
    mesh = Mesh(lambda x: F(P, x), d, d - m, h / 2)
    C = mesh.traverse(z[r < 1e-6][:5])
    return C, Z, bad
