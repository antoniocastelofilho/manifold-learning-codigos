"""Chapter 6: a closed curve reconstructed from noisy points."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from distances import distances
from normals import normals
from partition import fit, evaluate


def radius(t):
    return 1 + 0.25 * np.cos(3 * t)


rng = np.random.default_rng(0)
t = rng.uniform(0, 2 * np.pi, 1000)
X = radius(t)[:, None] * np.column_stack([np.cos(t), np.sin(t)])
X = X + 0.005 * rng.normal(size=X.shape)
N = normals(X, np.argsort(distances(X), axis=1)[:, :15])

print("The contour F = 0 compared with the curve r = 1 + cos(3t)/4")
print("   h   local functions   mean error")
a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
direction = np.column_stack([np.cos(a), np.sin(a)])
for h in (0.4, 0.2, 0.1):
    centers = (np.unique(np.floor(X / h), axis=0) + 0.5) * h
    F = [fit(X, N, c, 0.75 * np.sqrt(2) * h, 2) for c in centers]
    low, high = radius(a) - 0.05, radius(a) + 0.05
    sign = np.sign(evaluate(F, high[:, None] * direction))
    for _ in range(30):                    # bisection along each direction
        middle = (low + high) / 2
        outside = np.sign(evaluate(F, middle[:, None] * direction)) == sign
        high, low = np.where(outside, middle, high), np.where(outside, low, middle)
    error = np.sqrt(np.mean((middle - radius(a))**2))
    print("%.2f        %3d          %.4f" % (h, len(F), error))
