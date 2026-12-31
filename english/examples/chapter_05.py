"""Chapter 5: PCA and t-SNE of 600 digits, with the trustworthiness and the continuity."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from distances import distances
from pca import pca
from affinities import affinities
from tsne import tsne
from trustworthiness import trustworthiness

file = np.load(codes / "data" / "digits.npz")
X, label = file["X"][:600].astype(float), file["y"][:600]
D = distances(X)
Z = pca(X, 2)[2]
embeddings = (("PCA", Z),
         ("t-SNE", tsne(affinities(D, 30), 1e-4 * Z / Z[:, 0].std())))

print("        trustworthiness   continuity   neighbor accuracy")
for name, embedding in embeddings:
    E = distances(embedding)
    T, C = trustworthiness(D, E, 10)
    np.fill_diagonal(E, np.inf)
    accuracy = np.mean(label[E.argmin(axis=1)] == label)
    print("%-8s   %.3f            %.3f            %.3f" % (name, T, C, accuracy))
