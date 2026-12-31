"""Chapter 12: from a series with two rhythms to the torus, with the function that joins all the steps of the book."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from delays import delays
from mesh import boundary, components, euler
from orientable import orientable
from workflow import workflow
from surface import indexed

g = np.random.default_rng(5)
t = 0.1 * np.arange(20099)
x = np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1)
x = x + 0.3 * g.normal(size=len(t))
X = delays(x, 100, 1) / np.sqrt(50)
print("table of delays: %d rows, %d columns" % X.shape)

C, Z, bad = workflow(X, 4, 2, 0.3)
print("pairs of bases in contradiction: %.2f%%" % (100 * bad))
print("vertices, edges and polygons:", *C["num"])
print("V - E + F = %d; edges with error: %d; boundary edges: %d; pieces: %d" % (euler(C), *boundary(C), components(C)))
print("orientable:", "yes" if orientable(indexed(C)[1]) else "no")
