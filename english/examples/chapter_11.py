"""Chapter 11: a sphere hidden in R^32. First the PCA, then the block reconstruction and the correction."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from codimension import F
from correct import correct
from parallel import build_batch, align_levels

rng = np.random.default_rng(3)
Y = rng.normal(size=(10000, 3))
Y /= np.linalg.norm(Y, axis=1)[:, None]
Q = np.linalg.qr(rng.normal(size=(32, 32)))[0][:, :3]      # three orthonormal directions of R^32
X = Y @ Q.T + 0.02 * rng.normal(size=(10000, 32))


def distance(x):
    """Root mean square distance to the exact sphere, in R^32."""
    y = x @ Q
    outside = np.linalg.norm(x - y @ Q.T, axis=1)
    return np.sqrt(np.mean((np.linalg.norm(y, axis=1) - 1)**2 + outside**2))


mu = X.mean(axis=0)
w, V = np.linalg.eigh(np.cov(X.T))
w, V = w[::-1], V[:, ::-1]
print("largest variances of the PCA:", " ".join("%.4f" % a for a in w[:5]))
V = V[:, :3]
Z = (X - mu) @ V                                           # the data in 3 coordinates
P, levels, _ = align_levels(build_batch(Z, 2, 0.25))
print("%d supports, aligned in %d levels" % (len(P["c"]), levels))
z = correct(lambda x: F(P, x, True), Z[:2000])             # takes data points to the zeros of F
print("distance to the sphere: data in R^32 %.4f; after the PCA %.4f; at the zeros of F %.4f" % (
    distance(X), distance(Z @ V.T + mu), distance(z @ V.T + mu)))
print("largest |F| after two steps: %.1e" % np.abs(F(P, z)).max())
