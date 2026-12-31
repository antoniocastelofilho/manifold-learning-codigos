"""Chapter 8: from the torus in R^4 to the complex, first from the equation and then from the data."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from align import align
from codimension import build, overlapping, rotate, F, to_zeros
from continuation import continuation, zero
from mesh import Mesh, euler, components


def equation(x):
    """The two equations of the torus of radii 1 and 0.6, in each row of x."""
    return np.column_stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36])


def show(name, C):
    print("%-32s %6d %8d %9d   %6d  %6d" % (name, *C["num"], euler(C), components(C)))


# the code of the book, in the plane: a circle
h, shift = 0.2, np.array([0.03, 0.05])
f = lambda v: np.array([np.sum((np.array(v) * h + shift)**2) - 1])
S = next(((i, 0), (i + 1, 0)) for i in range(9) if zero(f, ((i, 0), (i + 1, 0))) is not None)
V, A = continuation(f, S)
print("circle: %d vertices and %d edges" % (len(V), len(A)))

print("%-32s vertices    edges   polygons  V-E+F  components" % "torus in R^4")
show("from the equation", Mesh(equation, 4, 2, 0.2).traverse(np.array([[1.0, 0, 0.6, 0]])))

rng = np.random.default_rng(1)
t = rng.uniform(0, 2 * np.pi, (10000, 2))
X = np.column_stack([np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])])
X = X + 0.01 * rng.normal(size=X.shape)
P = build(X, 2, 0.4)
P = rotate(P, align(P["N"], overlapping(P)[1]))
z, residual = to_zeros(P, X[:20])
show("from 10000 noisy data points", Mesh(lambda x: F(P, x), 4, 2, 0.2).traverse(z[residual < 1e-6][:3]))
