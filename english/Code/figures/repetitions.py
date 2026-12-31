"""Repeats with several random samples experiments that, in Chapters 4, 7 and 8, use only one.

Parts, on the command line: window, halves, images, tori. Each part takes a few minutes per processor."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
import codimension as cd
from mesh import Mesh, euler, boundary, components, triangles, project
from parallel import build_batch
parts = sys.argv[1:] or ["window", "halves", "images", "tori"]
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
two_pi = 2 * np.pi


def torus(q, sg, r):
    t = r.uniform(0, two_pi, (q, 2))
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])] + sg * r.normal(size=(q, 4))


def sphere(q, sg, r):
    x = r.normal(size=(q, 3))
    return x / np.linalg.norm(x, axis=1)[:, None] + sg * r.normal(size=(q, 3))


dist = {"torus": lambda x: np.hypot(np.hypot(x[:, 0], x[:, 1]) - 1, np.hypot(x[:, 2], x[:, 3]) - 0.6), "sphere": lambda x: np.linalg.norm(x, axis=1) - 1}
generate, chi = {"torus": torus, "sphere": sphere}, {"torus": 0, "sphere": 2}


def reconstruct(X, h):
    n = X.shape[1]
    P = build_batch(X, 2, h)
    E = cd.overlapping(P)[0]
    P = cd.rotate(P, cd.synchronize(P, E)[0])
    y, r = cd.to_zeros(P, X[:20])
    return P, E, Mesh(lambda x: cd.F(P, x), n, n - 2, h / 2).traverse(y[r < 1e-6][:3])


def shape_(C, name):
    return bool(euler(C) == chi[name] and boundary(C) == (0, 0) and components(C) == 1)


def one(a):
    name, q, sg, c, s = a
    try:
        C = reconstruct(generate[name](q, sg, np.random.default_rng(100 + s)), c * sg)[2]
        return a, shape_(C, name), rms(dist[name](C["P"]))
    except Exception:
        return a, False, np.nan


def halves(s):
    r = np.random.default_rng(200 + s)
    X = torus(20000, 0.02, r)
    h, L = 0.2, []
    for Y in (X[::2], X[1::2], X):
        P, E, C = reconstruct(Y, h)
        L.append((P, E, C))
    A, B, T = (l[2]["P"] for l in L)
    P, E = L[2][:2]
    nbr = X[cKDTree(X).query(X[:2000], 30)[1]]
    nbr = nbr - nbr.mean(1, keepdims=True)
    v = np.linalg.eigvalsh(np.einsum("ena,enb->eab", nbr, nbr) / 29)
    between = rms(np.linalg.norm(project(A, triangles(L[1][2])[0])[0] - A, axis=1))
    return [shape_(l[2], "torus") for l in L] + [between, rms(dist["torus"](A)), rms(dist["torus"](T)), np.sqrt(np.mean(v[:, :2])), cd.agreement(P, E).min()]


def image(a):
    from distances import distances
    from graph import graph
    from rotating_images import rotating_images
    from isomap import isomap
    from laplacian import laplacian
    from lle import lle_matrix, smallest
    from ltsa import ltsa_matrix
    sg, s = a
    r = np.random.default_rng(400 + s)
    ang = np.sort(r.uniform(0, two_pi, 720))
    X = rotating_images(ang)
    X = X + sg * r.normal(size=X.shape)
    D = distances(X)
    W = np.isfinite(graph(D, 20)) * 1.0
    np.fill_diagonal(W, 0)

    def error(Z):
        t = np.arctan2(Z[:, 1], Z[:, 0]); e = []
        for v in (1, -1):
            d = np.exp(1j * (v * t - ang)); e.append(np.degrees(np.mean(np.abs(np.angle(d / d.mean())))))
        return min(e)
    return [error(Z) for Z in (np.linalg.svd(X - X.mean(0), full_matrices=False)[0], isomap(D, 20, 2)[0], smallest(lle_matrix(X, D, 20), 2)[0], laplacian(W, 2)[0], smallest(ltsa_matrix(X, D, 20, 1), 2)[0])]


def product(a):
    from align import align
    m, h, s = a
    c = lambda t: np.stack([np.cos(t), np.sin(t)], 2).reshape(len(t), -1)
    r = np.random.default_rng(500 + s)
    q = 20000 if m == 2 else 40000
    P = cd.build(c(r.uniform(0, two_pi, (q, m))) + 0.03 * r.normal(size=(q, 2 * m)), m, h)
    E, V = cd.overlapping(P)
    P = cd.rotate(P, align(P["N"], V))
    z, e = cd.to_zeros(P, c(r.uniform(0, two_pi, (500, m))))
    z = z[e < 1e-6].reshape(-1, m, 2)
    return a, 1000 * rms(np.linalg.norm(np.linalg.norm(z, axis=2) - 1, axis=1))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        if "window" in parts:
            cases = [("torus", 20000, 0.08), ("torus", 5000, 0.08), ("sphere", 10000, 0.08), ("sphere", 2500, 0.08), ("torus", 20000, 0.04)]
            for n, q, sg in cases:
                R = list(ex.map(one, [(n, q, sg, c, s) for c in (2, 2.5, 3, 3.5, 4) for s in range(10)]))
                print(n, q, sg, [(c, sum(b for a, b, _ in R if a[3] == c), round(float(np.nanmedian([e for a, _, e in R if a[3] == c])), 4)) for c in (2, 2.5, 3, 3.5, 4)], flush=True)
        if "halves" in parts:
            R = np.array(list(ex.map(halves, range(10))))
            print("right shapes (half, half, all):", R[:, :3].sum(0), "\nbetween halves, half to the torus, all to the torus, estimated sigma, smallest agreement:", R[:, 3:].mean(0).round(4), "\nminimum", R[:, 3:].min(0).round(4), "\nmaximum", R[:, 3:].max(0).round(4))
        if "images" in parts:
            for sg in (0.01, 0.1, 0.3):
                R = np.array(list(ex.map(image, [(sg, s) for s in range(10)])))
                print("images", sg, "PCA, Isomap, LLE, Laplacian, LTSA: mean", R.mean(0).round(2), "deviation", R.std(0, ddof=1).round(2), flush=True)
        if "tori" in parts:
            for m, hs in ((2, (0.8, 0.4, 0.2)), (3, (0.8, 0.6, 0.4))):
                R = np.array([b for _, b in ex.map(product, [(m, h, s) for h in hs for s in range(10)])]).reshape(3, 10)
                print("product of %d circles, noise 0.03, h=%s: mean" % (m, hs), R.mean(1).round(1), "deviation", R.std(1, ddof=1).round(2), flush=True)
