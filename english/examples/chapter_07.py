"""Chapter 7: the torus in R^4, with codimension 2, reconstructed with aligned bases."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from align import align
from codimension import build, overlapping, rotate, agreement, to_zeros


def torus(t):
    return np.column_stack([np.cos(t[:, 0]), np.sin(t[:, 0]), np.cos(t[:, 1]), np.sin(t[:, 1])])


def distance(x):
    """Distance from each point to the exact torus."""
    r = np.linalg.norm(x.reshape(-1, 2, 2), axis=2)
    return np.sqrt(np.sum((r - 1)**2, axis=1))


rng = np.random.default_rng(2)
X = torus(rng.uniform(0, 2 * np.pi, (10000, 2)))
x = torus(rng.uniform(0, 2 * np.pi, (300, 2))) + 0.02 * rng.normal(size=(300, 4))
print("mean distance to the torus of the starting points: %.4f" % distance(x).mean())
print("   h   supports   pairs that violate the alignment   distance after the projection")
for h in (0.8, 0.4):
    P = build(X, 2, h)
    E, neighbors = overlapping(P)
    P = rotate(P, align(P["N"], neighbors))
    z, residual = to_zeros(P, x)
    reached = residual < 1e-6                  # the points that reached a zero of F
    print("%.1f      %4d              %4.1f%%                         %.4f" % (h, len(P["c"]),
          100 * np.mean(agreement(P, E) <= 0), distance(z[reached]).mean()))
