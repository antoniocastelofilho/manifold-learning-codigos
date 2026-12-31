"""Generates the figures and the numbers of the tables of Chapter 1."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from rotating_images import rotating_images
from distances import distances
from distance_summary import distance_summary
from shuffle import shuffle

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
plain = lambda v: "%g" % v
above = lambda D: D[np.triu_indices(len(D), 1)]

# the two data sets of the chapter
rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
clean = rotating_images(ang)
images = clean + 0.01 * rng.normal(size=clean.shape)
file = np.load(root / "Code/data/digits.npz")
digits, label = file["X"].astype(float), file["y"]


def panel(a, x, p, vmax=None):
    a.imshow(x.reshape(p, p), cmap="gray_r", vmin=0, vmax=vmax, interpolation="nearest")
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")


# sample of the data
fig, ax = plt.subplots(2, 8, figsize=(4.8, 1.3), layout="constrained")
for j, i in enumerate(np.linspace(0, 719, 9).astype(int)[:8]):
    panel(ax[0, j], images[i], 32, 1)
    panel(ax[1, j], digits[[0, 11, 2, 13, 4, 15, 6, 17][j]], 8, 16)
fig.savefig(root / "Figures/data.pdf")

# same means, variances and correlation
q = 400
t = 2 * np.pi * np.arange(q) / q
cross_data = np.r_[np.c_[rng.uniform(-1, 1, q // 2), np.zeros(q // 2)], np.c_[np.zeros(q // 2), rng.uniform(-1, 1, q // 2)]]
samples = [rng.normal(size=(q, 2)), np.c_[np.cos(t), np.sin(t)] + 0.03 * rng.normal(size=(q, 2)),
            cross_data + 0.03 * rng.normal(size=(q, 2))]
fig, ax = plt.subplots(1, 4, figsize=(4.8, 1.35), layout="constrained")
for a, Y in zip(ax, samples):
    Y = Y - Y.mean(0)
    Y = Y @ np.linalg.inv(np.linalg.cholesky(Y.T @ Y / q)).T
    print("means", Y.mean(0).round(12), "covariance", (Y.T @ Y / q).round(12).tolist())
    a.plot(Y[:, 0], Y[:, 1], "o", ms=1.1, color=colors[0], mew=0)
    a.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(visible=True, lw=0.4, color="0.6")
panel(ax[3], images.mean(0), 32, 1)
fig.savefig(root / "Figures/summaries.pdf")
print("distance from the mean to the nearest image", np.linalg.norm(images - images.mean(0), axis=1).min(),
      "median between images", np.median(above(distances(images))))

# concentration of the distances
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for n, style, color in ((2, ":", "0.45"), (10, "--", colors[1]), (100, "-.", colors[2]), (1000, "-", colors[0])):
    d = above(distances(rng.random((1000, n))))
    h, e = np.histogram(d / d.mean(), bins=np.linspace(0, 2.6, 131), density=True)
    a.plot((e[1:] + e[:-1]) / 2, h / h.max(), style, color=color, lw=1.2, label="$n=%d$" % n)
a.set(xlabel="distance / mean distance", yticks=[], ylabel="frequency"); a.spines["left"].set_visible(False)
a.legend(loc="upper right", fontsize=8, handlelength=1.8, borderpad=0)
ns = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
laws = {"uniform": (lambda n: rng.random((500, n)), "o", colors[0]), "normal": (lambda n: rng.normal(size=(500, n)), "^", colors[1])}
for name, (law, m, color) in laws.items():
    v = [distance_summary(distances(law(n)))[0] for n in ns]
    b.loglog(ns, v, m, ms=3, color=color, label=name)
    print(name, dict(zip(ns, np.round(np.array(v) * np.sqrt(ns), 3))))
b.loglog(ns, 0.5916 / np.sqrt(ns), "-", color=colors[0], lw=0.8); b.loglog(ns, 0.7071 / np.sqrt(ns), "-", color=colors[1], lw=0.8)
b.set(xlabel="$n$", ylabel="relative variation"); b.minorticks_off()
b.set_yticks([1, 0.1, 0.01], ["1", "0.1", "0.01"]); b.legend(fontsize=8, handletextpad=0.1, borderpad=0)
fig.savefig(root / "Figures/concentration.pdf")
for n in (1, 2, 10, 100, 1000, 10000):
    D = distances(rng.random((500, n))); d = above(D); r = distance_summary(D)
    print("n %5d variation %.4f smallest %.4f neighbor %.4f largest %.4f" % (n, r[0], d.min() / d.mean(), r[1], d.max() / d.mean()))

# distance between an image and the rotated image
g = np.radians(np.arange(0, 361))
J = rotating_images(g)
d0 = np.linalg.norm(J - J[0], axis=1)
print("1 degree %.3f, 5 degrees %.3f, 10 degrees %.3f, maximum %.3f at %d, 90: %.2f 180: %.2f" % (d0[1], d0[5], d0[10], d0.max(), d0.argmax(), d0[90], d0[180]))
print("L per turn", np.linalg.norm(np.diff(J, axis=0), axis=1).max() * 360, "minimum", np.linalg.norm(np.diff(J, axis=0), axis=1).min() * 360)
fig, a = plt.subplots(figsize=(3.6, 1.9), layout="constrained")
a.plot(np.arange(361), d0, color=colors[0], lw=1.3)
a.plot(np.arange(41), d0[1] * np.arange(41), "--", color=colors[1], lw=1)
a.set(xlabel="angle between the images (degrees)", ylabel="distance", ylim=(0, 14)); a.set_xticks([0, 90, 180, 270, 360])
fig.savefig(root / "Figures/angle.pdf")

# the distances in the data, in the shuffled data and in random points
fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for a, (name, X) in zip(ax, (("rotating images", images), ("handwritten digits", digits))):
    cases = (("data", X, "-", colors[0]), ("shuffled", shuffle(X, rng), "--", colors[1]),
             ("random", rng.random(X.shape), ":", "0.4"))
    for rot, Y, style, color in cases:
        D = distances(Y); d = above(D)
        print(name, rot, "variation %.4f neighbor %.4f quadratic mean %.4f mean %.4f" % (*distance_summary(D), np.mean(d**2), d.mean()),
              "theoretical var", 2 * Y.var(0).sum() * len(Y) / (len(Y) - 1))
        h, e = np.histogram(d / d.mean(), bins=np.linspace(0, 1.8, 121), density=True)
        a.plot((e[1:] + e[:-1]) / 2, h / h.max(), style, color=color, lw=1.2, label=rot)
    a.set(xlabel="distance / mean distance", yticks=[]); a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"]); a.set_title(name, fontsize=9)
ax[0].legend(loc="upper left", fontsize=8, handlelength=1.5, borderpad=0)
fig.savefig(root / "Figures/comparison.pdf")

# neighbors: the angle and the digit
D = distances(images); np.fill_diagonal(D, np.inf); v = D.argmin(1)
e = np.degrees(np.abs((ang - ang[v] + np.pi) % (2 * np.pi) - np.pi))
print("angle of the neighbor: median %.3f, maximum %.3f; median distance %.3f; noise %.3f" % (np.median(e), e.max(), np.median(D.min(1)), 0.01 * np.sqrt(2048)))
DL = distances(clean); np.fill_diagonal(DL, np.inf); print("without noise, neighbor", np.median(DL.min(1)))
D = distances(digits); np.fill_diagonal(D, np.inf); v = D.argmin(1)
print("neighbor with the same digit %.4f" % np.mean(label[v] == label), "of", len(label), np.sum(label[v] != label))
s = digits.std(0); print("constant pixels", np.sum(s == 0), "positive deviations", np.sort(s[s > 0])[:6].round(3), s.max())
Z = (digits[:, s > 0] - digits.mean(0)[s > 0]) / s[s > 0]
DZ = distances(Z); np.fill_diagonal(DZ, np.inf)
print("standardized: same digit %.4f" % np.mean(label[DZ.argmin(1)] == label), distance_summary(distances(Z)))
chosen = [int(np.flatnonzero(label == c)[0]) for c in (3, 8)]
wrong = int(np.flatnonzero(label[v] != label)[0]); chosen.append(wrong)
fig, ax = plt.subplots(3, 7, figsize=(4.2, 1.9), layout="constrained")
for l, i in enumerate(chosen):
    o = np.argsort(D[i]); print(label[i], label[o[:5]], D[i][o[:5]].round(1), "farthest", label[o[-2]], D[i][o[-2]].round(1))
    for c, k in enumerate([i, *o[:5], o[-2]]):
        panel(ax[l, c], digits[k], 8, 16)
        if l == 0:
            ax[l, c].set_title(["data point", "1st", "2nd", "3rd", "4th", "5th", "last"][c], fontsize=8)
fig.savefig(root / "Figures/neighbors.pdf")

# exercise: images with more noise
for sig in (0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    X = clean + sig * rng.normal(size=clean.shape); D = distances(X); r = distance_summary(D); np.fill_diagonal(D, np.inf)
    v = D.argmin(1); e = np.degrees(np.abs((ang - ang[v] + np.pi) % (2 * np.pi) - np.pi))
    print("noise %.2f variation %.3f neighbor %.3f median error %.2f p90 %.1f, sigma sqrt(2n) %.2f" % (sig, *r, np.median(e), np.quantile(e, .9), sig * np.sqrt(2048)))
# exercise: normal and bits
for n in (10, 100, 1000):
    print(n, [distance_summary(distances(Y.astype(float)))[0].round(4) for Y in (rng.normal(size=(500, n)), rng.integers(0, 2, (500, n)))],
          np.round([0.5**.5 / n**.5, .5 / n**.5], 4))
# exercise: standardized variables
P = np.array([[1.60, 60], [1.90, 61], [1.61, 64]]); print("people", distances(P).round(3).tolist(), distances(P * [100, 1]).round(2).tolist(), distances((P - P.mean(0)) / P.std(0)).round(2).tolist(), P.mean(0), P.std(0))
