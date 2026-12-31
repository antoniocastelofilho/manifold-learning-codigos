"""Chapter 3: dimension of the rotating images and of the Swiss roll at several scales."""
from pathlib import Path
import sys
codes = Path(__file__).resolve().parents[1] / "Code"
sys.path.insert(0, str(codes / "python"))
import numpy as np
from rotating_images import rotating_images
from swiss_roll import swiss_roll
from distances import distances
from dimension_pca import dimension_pca
from dimension_distances import dimension_distances

rng = np.random.default_rng(1)
images = rotating_images(np.sort(rng.uniform(0, 2 * np.pi, 720)))
images = images + 0.01 * rng.normal(size=images.shape)
roll = swiss_roll(2000, np.random.default_rng(2))[0]

for name, X, m in (("rotating images", images, 1), ("Swiss roll, no noise", roll, 2)):
    D = distances(X)
    print("%s (dimension %d)" % (name, m))
    print("   K   local PCA   distances")
    for K in (10, 20, 40, 80):
        d = dimension_pca(X, D, K, range(0, len(X), 20))
        print("%4d   %d           %.1f" % (K, np.bincount(d).argmax(), dimension_distances(D, K)))
