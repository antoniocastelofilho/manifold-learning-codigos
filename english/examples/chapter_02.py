"""Chapter 2: principal components of the digits (Table 2.2) and of the Swiss roll."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from distances import distances
from pca import pca
from mds import mds
from swiss_roll import swiss_roll

file = np.load(codes / "data" / "digits.npz")
digits, label = file["X"].astype(float), file["y"]
Z, s = pca(digits, 64)[2:]
print("digits: variance and accuracy of the nearest neighbor with d coordinates")
print("   d   variance    accuracy")
for d in (1, 2, 3, 5, 10, 20, 30, 64):
    D = distances(Z[:, :d])
    np.fill_diagonal(D, np.inf)
    accuracy = np.mean(label[D.argmin(axis=1)] == label)
    print("%4d   %.2f        %.3f" % (d, np.sum(s[:d]**2) / np.sum(s**2), accuracy))

X, t, y = swiss_roll(500, np.random.default_rng(2))
s = pca(X, 2)[3]
print("Swiss roll: fraction of the variance of each component:", (s**2 / np.sum(s**2)).round(2))
difference = np.abs(np.abs(mds(distances(X), 2)) - np.abs(pca(X, 2)[2])).max()
print("Swiss roll: largest difference between MDS and PCA, up to signs: %.0e" % difference)
