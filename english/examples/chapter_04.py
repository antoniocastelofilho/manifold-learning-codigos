"""Chapter 4: the Swiss roll unrolled by the spectral methods."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from swiss_roll import swiss_roll
from distances import distances
from graph import graph
from isomap import isomap
from laplacian import laplacian
from lle import lle_matrix, smallest
from ltsa import ltsa_matrix
from pca import pca

X, t, y = swiss_roll(1000, np.random.default_rng(2))
sheet = np.column_stack([0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)), y])
sheet = sheet - sheet.mean(axis=0)
D = distances(X)
K = 10
W = np.isfinite(graph(D, K)).astype(float)


def goodness(Z):
    """Fraction of the variance of the coordinates of the sheet explained
    by an affine function of the map Z, for the worse of the two."""
    A = np.column_stack([np.ones(len(Z)), Z])
    E = sheet - A @ np.linalg.lstsq(A, sheet, rcond=None)[0]
    return (1 - np.sum(E**2, axis=0) / np.sum(sheet**2, axis=0)).min()


embeddings = (("PCA", pca(X, 2)[2]),
         ("Isomap", isomap(D, K, 2)[0]),
         ("LLE", smallest(lle_matrix(X, D, K), 2)[0]),
         ("LTSA", smallest(ltsa_matrix(X, D, K, 2), 2)[0]),
         ("Laplacian, d=2", laplacian(W, 2)[0]),
         ("Laplacian, d=8", laplacian(W, 8)[0]))
print("Swiss roll with %d points and K = %d neighbors (1 is the perfect sheet)" % (len(X), K))
for name, Z in embeddings:
    print("%-16s %.3f" % (name, goodness(Z)))
