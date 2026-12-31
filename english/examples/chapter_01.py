"""Chapter 1: the distances in the data and in the shuffled data (Table 1.3)."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from rotating_images import rotating_images
from distances import distances
from distance_summary import distance_summary
from shuffle import shuffle

rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
images = rotating_images(ang)
images = images + 0.01 * rng.normal(size=images.shape)
file = np.load(codes / "data" / "digits.npz")
digits, label = file["X"].astype(float), file["y"]

print("                             variation   neighbor")
for name, X in (("rotating images", images), ("handwritten digits", digits)):
    print("%-28s %.3f      %.3f" % (name, *distance_summary(distances(X))))
    print("%-28s %.3f      %.3f" % ("  shuffled", *distance_summary(distances(shuffle(X, rng)))))

D = distances(digits)
np.fill_diagonal(D, np.inf)
same = np.sum(label[D.argmin(axis=1)] == label)
print("the nearest neighbor is the same digit in %d of the %d cases" % (same, len(label)))
