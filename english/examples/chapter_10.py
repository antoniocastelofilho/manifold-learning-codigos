"""Chapter 10: eigenvalues of the Laplacian and distances by the heat method on a sphere."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from scipy.sparse.linalg import eigsh
from heat import distance
from cotangents import cotangents
from mesh import Mesh
from surface import indexed

sphere = lambda x: np.sum(x**2, axis=1, keepdims=True) - 1
P, T = indexed(Mesh(sphere, 3, 1, 0.2).traverse(np.array([[1.0, 0, 0]])))
L, M = cotangents(P, T)
print("sphere: %d vertices, %d triangles" % (len(P), len(T)))
print("area: %.3f (exact: %.3f)" % (M.diagonal().sum(), 4 * np.pi))

w = np.sort(eigsh(L.tocsc(), 9, M=M.tocsc(), sigma=-0.01, v0=np.ones(len(P)), return_eigenvectors=False))
print("eigenvalues:", " ".join("%.2f" % abs(a) for a in w))
print("exact:      ", " ".join("%.2f" % (l * (l + 1)) for l in range(3) for _ in range(2 * l + 1)))

d = distance(P, T, 0)
U = P / np.linalg.norm(P, axis=1)[:, None]
exact = np.arccos(np.clip(U @ U[0], -1, 1))
print("distances to a vertex, by the heat method: mean error %.1f%%" % (100 * np.mean(np.abs(d - exact)) / exact.mean()))
