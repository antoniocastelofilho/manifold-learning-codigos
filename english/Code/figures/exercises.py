"""Computations of the computer exercises solved in the appendix that are not in the files figures_chN.py.

Usage: python exercises.py 1.18 4.16 ... (without arguments, all). Exercise 5.16 uses scikit-learn and umap-learn."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from distances import distances
from rotating_images import rotating_images
wanted_list = sys.argv[1:]
wanted = lambda n: not wanted_list or n in wanted_list
rms = lambda e: np.sqrt(np.mean(np.asarray(e)**2))
two_pi = 2 * np.pi


def angle_error(Z, ang):
    t = np.arctan2(Z[:, 1], Z[:, 0]); e = []
    for v in (1, -1):
        d = np.exp(1j * (v * t - ang)); e.append(np.degrees(np.mean(np.abs(np.angle(d / d.mean())))))
    return min(e)


def angles_and_images(seed=0):
    r = np.random.default_rng(seed); a = np.sort(r.uniform(0, two_pi, 720)); return r, a, rotating_images(a)


if wanted("1.18"):
    s = np.arange(64); x, y = np.meshgrid(s, s)
    for rho in (1, 2, 4, 8):
        f = lambda c: np.exp(-((x - c)**2 + (y - 32)**2) / (2 * rho**2)).ravel(); D = np.array([np.linalg.norm(f(20) - f(20 + t)) for t in range(0, 33)])
        print("1.18 rho=%d: distance / limit" % rho, {t: round(D[t] / (np.sqrt(2 * np.pi) * rho), 3) for t in (1, 2, 4, 8, 16, 24)}, "formula at t=2rho: %.3f" % np.sqrt(1 - np.exp(-1)))

if wanted("2.18"):
    for sg in (0.01, 0.05, 0.2):
        r, a, L = angles_and_images(); X = L + sg * r.normal(size=L.shape); m = X.mean(0); U, S, V = np.linalg.svd(X - m, full_matrices=False)
        e = [np.sqrt(np.mean(np.sum((m + (U[:, :d] * S[:d]) @ V[:d] - L)**2, 1))) for d in range(1, 200)]
        print("2.18 noise %g: best d=%d, error %.3f, of the data point %.3f; above the threshold %d" % (sg, np.argmin(e) + 1, min(e), sg * 32, np.sum(S / 720**0.5 > sg * (1 + np.sqrt(1024 / 720)))))

if wanted("3.17"):
    from dimension_pca import dimension_pca
    from dimension_distances import dimension_distances
    for sg in (0, 0.01, 0.03, 0.1):
        r, a, L = angles_and_images(); X = L + sg * r.normal(size=L.shape); D = distances(X)
        print("3.17 noise %g:" % sg, [(K, round(dimension_distances(D, K), 1), round(float(np.mean(dimension_pca(X, D, K, range(0, 720, 6)) == 1)), 2)) for K in (5, 10, 20, 40, 80, 160)], "neighbor %.3f" % np.median(np.sort(D, 1)[:, 1]))

if wanted("4.16"):
    from isomap import isomap
    from lle import smallest
    from ltsa import ltsa_matrix
    r = np.random.default_rng(1); X = r.uniform(0, 1, (3200, 2)) * [3, 2]; X = X[~((np.abs(X[:, 0] - 1.5) < 0.75) & (np.abs(X[:, 1] - 1) < 0.5))][:2000]; D = distances(X)
    for name, Z in (("Isomap", isomap(D, 10, 2)[0]), ("LTSA", smallest(ltsa_matrix(X, D, 10, 2), 2)[0])):
        A = np.c_[X, np.ones(len(X))]; af = A @ np.linalg.lstsq(A, Z, rcond=None)[0]; B = np.c_[Z, np.ones(len(Z))]; W = B @ np.linalg.lstsq(B, X, rcond=None)[0]
        middle = np.abs(X[:, 1] - 1) < 0.06; inside = lambda s: np.sort(W[middle & (s * (X[:, 0] - 1.5) > 0), 0]); lx = inside(1)[0] - inside(-1)[-1]
        middle = np.abs(X[:, 0] - 1.5) < 0.06; dy = lambda s: np.sort(W[middle & (s * (X[:, 1] - 1) > 0), 1]); ly = dy(1)[0] - dy(-1)[-1]
        print("4.16", name, "residual of the best affine function %.4f; measured hole %.2f x %.2f (true 1.5 x 1)" % (rms(np.linalg.norm(W - X, axis=1)), lx, ly))

if wanted("4.17"):
    from graph import graph
    from graph_pca import graph_pca
    R = []
    for s in range(5):
        r, a, L = angles_and_images(s); X = L + 0.1 * r.normal(size=L.shape); A = X - X.mean(0); D = distances(X); m1 = np.linalg.eigvalsh(A @ A.T)[-1]

        def lap(K):
            W = np.isfinite(graph(D, K)) * 1.0; np.fill_diagonal(W, 0); return np.diag(W.sum(1)) - W
        H = [lap(10), sum(lap(k) / k for k in range(1, 11))]
        R.append([[angle_error(graph_pca(A, h, b / (1 - b) * m1 / np.linalg.eigvalsh(h)[-1], 2)[0], a) for b in (0, 0.3, 0.6, 0.9, 0.99)] for h in H])
    print("4.17 beta 0, .3, .6, .9, .99; one graph", np.mean(R, 0)[0].round(2), "ten scales", np.mean(R, 0)[1].round(2))

if wanted("5.16"):
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.manifold import TSNE
    import umap
    for qa in (20, 200, 2000):
        r = np.random.default_rng(4); c = np.zeros((3, 10)); c[1, 0], c[2, 0] = 15, 100; g = np.repeat([0, 1, 2], (qa, 200, 200)); X = c[g] + np.array([1, 3, 1])[g, None] * r.normal(size=(len(g), 10))
        radius = lambda Z, k: rms(np.linalg.norm(Z[g == k] - Z[g == k].mean(0), axis=1))
        for name, Z in (("t-SNE", TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)), ("UMAP", umap.UMAP(random_state=0).fit_transform(X))):
            print("5.16", qa, name, "radius A / radius C in the map: %.2f (in the data %.2f); radius B / radius C: %.2f (%.2f)" % (radius(Z, 0) / radius(Z, 2), radius(X, 0) / radius(X, 2), radius(Z, 1) / radius(Z, 2), radius(X, 1) / radius(X, 2)), flush=True)

if wanted("5.17"):
    choose = lambda X, y: np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / X.std(0))[:20]

    def predict(X, y, T):
        c = [X[y == k].mean(0) for k in (0, 1)]; return np.sum((T - c[1])**2, 1) < np.sum((T - c[0])**2, 1)
    for q in (20, 100, 500, 2500):
        r = np.random.default_rng(0); L = []
        for _ in range(50 if q < 2000 else 10):
            X = r.normal(size=(q, 2000)); y = r.permutation(np.repeat([0, 1], q // 2)); S = choose(X, y); a = np.zeros(2)
            for te in r.permutation(q).reshape(5, -1):
                tr = np.setdiff1d(np.arange(q), te)
                for j, s in enumerate((S, choose(X[tr], y[tr]))):
                    a[j] += np.mean(predict(X[np.ix_(tr, s)], y[tr], X[np.ix_(te, s)]) == y[te]) / 5
            L.append(a)
        print("5.17 q=%d: accuracy with leakage %.3f, without %.3f" % (q, *np.mean(L, 0)), flush=True)

if any(wanted(n) for n in ("6.15", "6.16", "7.13", "7.14", "8.13", "8.14", "9.14", "10.12", "10.13", "11.11", "11.12", "11.13", "11.14", "12.11", "12.12")):
    import codimension as cd
    from align import align
    from mesh import Mesh, euler, boundary, components, trim, boundary_curves, edges, project
    from parallel import build_batch, align_levels, F_blocks
    from surface import indexed, weights
    from cotangents import cotangents

    def sinc(X, m, h, **k):
        P = build_batch(X, m, h, **k); E = cd.overlapping(P)[0]; P = cd.rotate(P, cd.synchronize(P, E)[0]); return P, np.mean(cd.agreement(P, E) < 0)

    def mesh(P, X, h):
        y, r = cd.to_zeros(P, X[:30]); n, k = X.shape[1], P["N"].shape[2]; return Mesh(lambda x: cd.F(P, x), n, k, h).traverse(y[r < 1e-6][:5])

    def curve(C, Z):
        """Position (0 to 1) along a closed curve and the projection."""
        nbr = [[] for _ in C["P"]]
        for a, b in edges(C):
            nbr[a].append(b); nbr[b].append(a)
        c = [0, nbr[0][0]]
        while c[-1] != 0:
            a, b = nbr[c[-1]]; c.append(b if a == c[-2] else a)
        Q, R = C["P"][c[:-1]], C["P"][c[1:]]; s = np.linalg.norm(R - Q, axis=1)
        u = np.clip(np.einsum("qen,en->qe", Z[:, None] - Q[None], R - Q) / s**2, 0, 1); y = Q[None] + u[..., None] * (R - Q)[None]
        k = np.linalg.norm(y - Z[:, None], axis=2).argmin(1); i = np.arange(len(Z)); return (np.r_[0, np.cumsum(s)][k] + u[i, k] * s[k]) / s.sum(), y[i, k]
    torus4 = lambda t: np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])]

if wanted("6.15"):
    from normals import normals
    for K in (6, 10, 20):
        L = []
        for s in range(20):
            r = np.random.default_rng(s); t = r.uniform(0, two_pi, 800); R = np.repeat([1, 1.1], 400); X = R[:, None] * np.c_[np.cos(t), np.sin(t)]; N = normals(X, cKDTree(X).query(X, K)[1])
            o = np.sign(np.sum(N * X, 1)); L.append([abs(o[:400].mean()), abs(o[400:].mean()), o[:400].mean() * o[400:].mean() > 0])
        print("6.15 K=%d: agreement within each circle %.2f %.2f; same direction in %d of 20" % ((K,) + tuple(np.mean(L, 0)[:2]) + (sum(l[2] for l in L),)))

if wanted("6.16"):
    import adaptive as ad
    b = 0.08; E = lambda t: np.c_[np.cos(t), b * np.sin(t)]; t = np.random.default_rng(0).uniform(0, two_pi, 3000); X = E(t); N = np.c_[b * np.cos(t), np.sin(t)]; N /= np.linalg.norm(N, axis=1)[:, None]
    source = Path(ad.__file__).read_text().replace("sheets = np.min(N[i] @ N[i].T) < 0", "sheets = False"); without = {}; exec(compile(source, "without_test", "exec"), without)
    from partition import evaluate
    c = (np.unique(np.floor(X / 0.8).astype(int), axis=0) + 0.5) * 0.8; T = cKDTree(E(np.linspace(0, two_pi, 400001))); x0 = E(np.linspace(0, two_pi, 1000)); e = 1e-5
    for name, kdtree in (("with the test", ad.tree), ("without the test", without["tree"])):
        for tol in (1e-1, 3e-2, 1e-2, 1e-3):
            P = [Q for a in c for Q in kdtree(X, N, a, 0.8, tol, 6)]; F = lambda x: evaluate(P, x); x = x0
            for _ in range(5):
                f = F(x); G = np.stack([(F(x + e * u) - F(x - e * u)) / 2 / e for u in np.eye(2)], 1); x = x - (f / np.sum(G * G, 1))[:, None] * G
            d = T.query(np.nan_to_num(x, nan=9))[0]; print("6.16", name, "tol=%g: %d supports, error %.1e, maximum %.1e" % (tol, len(P), rms(d), d.max()))

if wanted("7.13"):
    klein = lambda u, w: np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)
    r = np.random.default_rng(4); X = klein(*r.uniform(0, two_pi, (2, 20000))) + 0.02 * r.normal(size=(20000, 4)); u, w = r.uniform(0, two_pi, (2, 4000)); e = 1e-6
    A = np.stack([(klein(u + e, w) - klein(u - e, w)) / 2 / e, (klein(u, w + e) - klein(u, w - e)) / 2 / e], 2); Q = np.linalg.qr(A)[0]; z = r.normal(size=(4000, 4)); z -= np.einsum("eab,ecb,ec->ea", Q, Q, z); x = klein(u, w) + 0.05 * z / np.linalg.norm(z, axis=1)[:, None]
    for h in (0.2, 0.3):
        P = cd.build(X, 2, h); E, V = cd.overlapping(P); O = [np.linalg.qr(r.normal(size=(2, 2)))[0] for _ in P["c"]]
        for name, f in (("random", cd.F(cd.rotate(P, O), x)), ("breadth", cd.F(cd.rotate(P, align(P["N"], V)), x)), ("synchronized", cd.F(cd.rotate(P, cd.synchronize(P, E)[0]), x)), ("no bases", cd.section(P, x)[0])):
            q = np.linalg.norm(f, axis=1) / 0.05; print("7.13 h=%g %s: smallest ratio %.2f, below 0.5: %.1f%%" % (h, name, np.nanmin(q), 100 * np.mean(q < 0.5)))

if wanted("7.14") or wanted("8.14"):
    r, a, L = angles_and_images(); X = L + 0.1 * r.normal(size=L.shape); mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2]
    new = r.uniform(0, two_pi, 500); L2 = rotating_images(new); Y = L2 + 0.1 * r.normal(size=L2.shape)
    for d in (4, 6):
        Z, W = (X - mu) @ V[:d].T, (Y - mu) @ V[:d].T
        for h in (1.2, 1.5, 2.0):
            P, bad = sinc(Z, 1, h)
            if d == 4:
                C = mesh(P, Z, h / 2); f, y = curve(C, Z); e = min(np.degrees(np.mean(np.abs(np.angle(z / z.mean())))) for z in (np.exp(1j * (v * two_pi * f - a)) for v in (1, -1)))
                print("8.14 h=%g: %s, V-E=%d, components %d; angle error %.2f degrees" % (h, C["num"], euler(C), components(C), e))
            else:
                y, s = cd.to_zeros(P, W); ok = s < 1e-6; print("7.14 h=%g: contradictions %.3f, converged %.3f; distance to the noise-free image: data point %.2f, PCA with 6 %.2f, curve %.2f" % (h, bad, ok.mean(), rms(np.linalg.norm(Y - L2, axis=1)), rms(np.linalg.norm(W @ V[:d] + mu - L2, axis=1)), rms(np.linalg.norm(y[ok] @ V[:d] + mu - L2[ok], axis=1))))
    G = rotating_images(two_pi * np.arange(3600) / 3600); print("7.14 limit: distance from the clean images to the space of 6 dimensions %.2f" % rms(np.linalg.norm((G - mu) - (G - mu) @ V[:6].T @ V[:6], axis=1)))

if wanted("8.13"):
    for q in (6000, 12000, 24000):
        r = np.random.default_rng(3); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q); X = np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + 0.008 * r.normal(size=(q, 3))
        for h in (0.1, 0.15, 0.2, 0.25):
            C = mesh(sinc(X, 2, h)[0], X, min(h / 2, 0.08)); d = cKDTree(X).query(C["P"])[0]
            print("8.13 q=%d h=%g:" % (q, h), "; ".join("tau=%g: %d comp., %d curves, chi %d" % (tau, components(D), boundary_curves(D), euler(D)) for tau in (0.035, 0.05, 0.07) for D in [trim(C, d < tau)]), flush=True)

if wanted("9.14"):
    from homology import rips, reduce

    def loop(X):
        F, e, dim = rips(distances(X), 2.0); return max(((e[j] - e[i], e[i], e[j]) for i, j in reduce(F)[0].items() if dim[i] == 1), default=(0, 0, 0))
    for m in (0, 1, 5, 10, 20):
        A = []
        for s in range(5):
            r = np.random.default_rng(s); t = r.uniform(0, two_pi, 80); X = np.c_[np.cos(t), np.sin(t)] + 0.05 * r.normal(size=(80, 2)); Y = np.sqrt(r.uniform(0, 1, m))[:, None] * (lambda a: np.c_[np.cos(a), np.sin(a)])(r.uniform(0, two_pi, m)); Z = np.r_[X, Y]
            d = np.sort(distances(Z), 1)[:, 5]; b = d < 2 * np.median(d); A.append(loop(Z)[:1] + loop(Z[b])[:1] + (np.sum(~b[80:]), np.sum(~b[:80])))
        print("9.14 %d extra points: duration %.2f; after the cleaning %.2f; removed %.1f of them and %.1f of the circle" % ((m,) + tuple(np.mean(A, 0))), flush=True)

if wanted("10.12") or wanted("10.13"):
    from heat import distance
    from scipy.sparse.linalg import eigsh
    exact = lambda R: indexed(Mesh(lambda x: np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - R * R], 1), 4, 2, 0.1).traverse(np.array([[1.0, 0, R, 0]])))

if wanted("10.12"):
    for R in (0.6, 1.0):
        P, T = exact(R); L, M = cotangents(P, T); w, U = eigsh(L.tocsc(), 12, M=M.tocsc(), sigma=-0.01, v0=np.random.default_rng(0).normal(size=len(P))); o = np.argsort(w); w, U = w[o], U[:, o]
        u, v = np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 3], P[:, 2]); print("10.12 radius", R, "eigenvalues", w[:8].round(3))
        for i in ((1, 2), (3, 4)):
            print("   pair", i, "error when reading u: %.2f degrees; v: %.2f" % (angle_error(U[:, i], u), angle_error(U[:, i], v)))
        z = [np.exp(1j * (k * v)) for k in (1, 2)]; print("   pair (3, 4) read as 2u: %.2f degrees" % angle_error(U[:, [3, 4]], 2 * u))

if wanted("10.13"):
    S = indexed(Mesh(lambda x: np.sum(x**2, 1, keepdims=True) - 1, 3, 1, 0.1).traverse(np.array([[1.0, 0, 0]]))); T4 = exact(0.6); back = lambda a: np.abs((a + np.pi) % two_pi - np.pi)
    for c in (1, 4, 16, 64, 256, 1024, 4096):
        P, T = S; d = distance(P, T, 0, c); e = np.arccos(np.clip(P @ P[0] / np.linalg.norm(P, axis=1) / np.linalg.norm(P[0]), -1, 1)); a = rms(d - e) / rms(e)
        P, T = T4; d = distance(P, T, 0, c); u, v = np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 3], P[:, 2]); e = np.hypot(back(u - u[0]), 0.6 * back(v - v[0])); print("10.13 c=%d: relative error on the sphere %.4f, on the torus %.4f" % (c, a, rms(d - e) / rms(e)), flush=True)

if wanted("11.11"):
    g, D = np.random.default_rng(1), 30; amp = [(2, 1.0), (1, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]; cv = lambda t: np.concatenate([[a * np.cos(j * t), a * np.sin(j * t)] for j, a in amp]).T; Q = np.linalg.qr(g.normal(size=(D, D)))[0][:, :10]
    X = cv(g.uniform(0, two_pi, 3000)) @ Q.T + 0.1 * g.normal(size=(3000, D)); mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2]; G = cKDTree(cv(np.linspace(0, two_pi, 4000)) @ Q.T)
    for h in (0.15, 0.3, 0.45, 0.6):
        for d in (3, 4, 5, 6):
            Z = (X - mu) @ V[:d].T
            try:
                P, bad = sinc(Z, 1, h); C = mesh(P, Z, h / 2 if d < 5 else 0.75 * h); b = boundary(C)[1]; print("11.11 h=%g d=%d: %s, loose ends %d, components %d, error %.3f, contradictions %.3f" % (h, d, C["num"], b, components(C), rms(G.query(C["P"] @ V[:d] + mu)[0]), bad), flush=True)
            except Exception as e:
                print("11.11 h=%g d=%d: failed" % (h, d), type(e).__name__)

if wanted("11.12"):
    from network import create, train, evaluate_network
    from correct import correct
    g, q = np.random.default_rng(7), 40000; emb = lambda u, v: np.c_[np.cos(u), np.sin(u), np.cos(v), np.sin(v), 0.5 * np.cos(u + v), 0.5 * np.sin(u + v)]; X = emb(*g.uniform(0, two_pi, (2, q))) + 0.01 * g.normal(size=(q, 6)); P, bad = sinc(X, 2, 0.2); a = np.linspace(0, two_pi, 500, endpoint=False); G = cKDTree(emb(*[b.ravel() for b in np.meshgrid(a, a)]))
    for radius in [float(a) for a in sys.argv[2:]] or (0.33, 0.1):
        x = g.normal(size=(80000, 6)); x *= (radius * np.sqrt(g.uniform(size=80000)) / np.linalg.norm(x, axis=1))[:, None]; x += X[g.integers(q, size=80000)]; y = F_blocks(P, x, 1); ok = np.isfinite(y[:, 0]); r = create([6, 96, 96, 4]); e = train(r, x[ok], y[ok], 6000)
        for s in (0.1, 0.3, 1.0):
            z = g.uniform(-2, 2, (1000, 6)) if s == 1.0 else X[:1000] + (lambda w: s * w / np.linalg.norm(w, axis=1)[:, None])(g.normal(size=(1000, 6))); y = correct(lambda t: evaluate_network(r, t, True), z, 30); n = np.linalg.norm(evaluate_network(r, y), axis=1); d = G.query(np.nan_to_num(y, nan=99))[0]; print("11.12 training up to %g, start at %g (1: random in the cube of side 4): reached a zero %.3f; of these, more than 0.05 from the torus: %.4f" % (radius, s, np.mean(n < 1e-3), np.mean(d[n < 1e-3] > 0.05)), flush=True)

if wanted("11.13"):
    from network import create, train, evaluate_network
    r0 = np.random.default_rng(0); X = torus4(r0.uniform(0, two_pi, (4000, 2))) + 0.01 * r0.normal(size=(4000, 4)); Y = torus4(r0.uniform(0, two_pi, (20000, 2)))
    for d in (2, 3, 4):
        L = []
        for s in range(3):
            r = create([4, 64, 64, d, 64, 64, 4], s); train(r, X, X, 8000, 512); e = np.linalg.norm(evaluate_network(r, Y) - Y, axis=1); L.append((rms(e), e.max()))
        print("11.13 code of dimension %d: mean and maximum error for three seeds" % d, np.round(L, 3).tolist(), flush=True)

if wanted("11.14"):
    from cubes import vertices_near, count_kuhn, dual_surface, betti_cubes
    sph = lambda g, q: (lambda x: x / np.linalg.norm(x, axis=1)[:, None])(g.normal(size=(q, 3)))
    g = np.random.default_rng(32); b = sph(g, 200000); b = b[g.uniform(size=len(b)) < ((1 + 0.45 * b[:, 0]) / 1.45)**2][:50000]; X = np.c_[(1 + 0.45 * b[:, :1]) * sph(g, 50000), 0.45 * b[:, 1:]] + 0.01 * g.normal(size=(50000, 5))
    dist = lambda x: np.abs(np.sqrt((np.linalg.norm(x[:, :3], axis=1) - 1)**2 + np.sum(x[:, 3:5]**2, 1)) - 0.45)
    for h in [float(a) for a in wanted_list if a.startswith("0.")] or (0.17, 0.2, 0.25, 0.3):
        for minimum in (10, 30):
            P = build_batch(X, 4, h, 1, minimum=minimum); P = align_levels(P)[0]; o = h * 0.3819 * np.sqrt(np.arange(2, 7)); v = vertices_near(X, h, o); y = F_blocks(P, v * h + o, 1, extend=True)[:, 0]; s = np.sign(y).astype(np.int8); r = betti_cubes(dual_surface(v, s)); m = cKDTree(X).query_ball_point(P["c"][::20], P["R"], return_length=True)
            print("11.14 h=%g minimum %d: supports %d, points per support (median) %d, Betti" % (h, minimum, len(P["c"]), np.median(m)), r[0], flush=True)

if wanted("12.11"):
    r = np.random.default_rng(0); t = 0.1 * np.arange(20100); x = np.cos(t) + 0.6 * np.cos(2 * t) + 0.1 * r.normal(size=20100)
    X = np.stack([x[i:20000 + i] for i in range(100)], 1)[::4]; mu = X.mean(0); U, S, V = np.linalg.svd(X - mu, full_matrices=False); print("12.11 variances", (S[:6]**2 / np.sum(S**2)).round(3)); Z = (X - mu) @ V[:4].T; e = Z.std(); Z = Z / np.sqrt(np.mean(np.sum(Z**2, 1)))
    for m, h in ((1, 0.2), (1, 0.3), (2, 0.2), (2, 0.3)):
        try:
            P, bad = sinc(Z, m, h); C = mesh(P, Z, h / 2); print("12.11 m=%d h=%g:" % (m, h), C["num"], "chi", euler(C), "boundary", boundary(C), "components", components(C), "contradictions %.3f" % bad, flush=True)
        except Exception as e:
            print("12.11 m=%d h=%g failed" % (m, h), type(e).__name__)

if wanted("12.12"):
    source = (Path(__file__).parent / "figures_ch12.py").read_text(); i = source.index("def burgers("); exec(source[i:source.index('if "burgers" in parts')])
    g = np.random.default_rng(3); a, nu = g.uniform(size=7000), g.uniform(0.005, 0.03, 7000); U = burgers(a, nu); B = U + 0.02 * g.normal(size=U.shape); mu = B[:6000].mean(0); V = np.linalg.svd(B[:6000] - mu, full_matrices=False)[2]
    e = {k: np.mean(np.linalg.norm((B[6000:] - mu) @ V[:k].T @ V[:k] + mu - U[6000:], axis=1) / np.linalg.norm(U[6000:], axis=1)) for k in range(2, 41, 2)}; l = {k: np.mean(np.linalg.norm((U[6000:] - mu) @ V[:k].T @ V[:k] + mu - U[6000:], axis=1) / np.linalg.norm(U[6000:], axis=1)) for k in range(2, 41, 2)}
    print("12.12 error with noise", {k: round(v, 4) for k, v in e.items()}); print("12.12 error without noise in the new data", {k: round(v, 4) for k, v in l.items()})
    for h in (0.1, 0.15, 0.2):
        Z = (B[:6000] - mu) @ V[:4].T; Z = Z / rms(np.linalg.norm(Z, axis=1)); P, bad = sinc(Z, 2, h)
        C = mesh(P, Z, h / 2); C = trim(C, cKDTree(Z).query(C["P"], 3)[0][:, -1] < 0.35 * h); print("12.12 h=%g: contradictions %.3f, chi %d, boundary curves %d, components %d" % (h, bad, euler(C), boundary_curves(C), components(C)), flush=True)
