"""Chapter 9: the Betti numbers of a torus and the loop that appears in a point cloud."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from distances import distances
from homology import betti, reduce, rips
from mesh import Mesh, euler
from topology import faces


def equation(x):
    """The two equations of the torus of radii 1 and 0.6 in R^4."""
    return np.column_stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36])


C = Mesh(equation, 4, 2, 0.2).traverse(np.array([[1.0, 0, 0.6, 0]]))
print("torus in R^4: %d cells, characteristic %d, Betti numbers %s" % (sum(C["num"]), euler(C), betti(*faces(C))))

rng = np.random.default_rng(1)
t = rng.uniform(0, 2 * np.pi, 80)
X = np.column_stack([np.cos(t), np.sin(t)]) + 0.05 * rng.normal(size=(80, 2))
F, scale, dim = rips(distances(X), 2.0)
pairs = reduce(F)[0]
loops = sorted(((scale[j] - scale[i], scale[i], scale[j]) for i, j in pairs.items() if dim[i] == 1), reverse=True)
print("80 points around a circle: %d cells" % len(F))
for duration, birth, death in [l for l in loops if l[0] > 0.05]:
    print("   loop born at %.2f and dead at %.2f" % (birth, death))
