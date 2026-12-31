"""Generates the figures and the numbers of the tables of Chapter 8.

Parts, on the command line: plane, order, window (with the noise: window 0.02; stores the numbers in
Code/data/window.json), window_figure, surfaces, exercises."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from align import align
from codimension import build, overlapping, rotate, agreement, F, to_zeros, section, section_to_zeros
from continuation import continuation
from mesh import Mesh, euler, boundary, components, triangles, area, project, trim, boundary_curves

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
nums = [float(a) for a in sys.argv[1:] if a[0].isdigit()]
parts = [a for a in sys.argv[1:] if not a[0].isdigit()] or ["plane", "order", "window", "window_figure", "surfaces", "exercises"]
rms = lambda d: np.sqrt(np.mean(d**2))
two_pi = 2 * np.pi
radius = 0.6


def torus(t):
    return np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), radius * np.cos(t[:, 1]), radius * np.sin(t[:, 1])]


def torus_distance(x):
    return np.hypot(np.hypot(x[:, 0], x[:, 1]) - 1, np.hypot(x[:, 2], x[:, 3]) - radius)


def angles(x):
    return np.arctan2(x[:, 1], x[:, 0]), np.arctan2(x[:, 3], x[:, 2])


def exact(x):
    return np.stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - radius**2], 1)


def function(X, m, h):
    """Function of Chapter 7, with the bases aligned breadth first, and three points of its zeros."""
    P = build(X, m, h); E, V = overlapping(P); P = rotate(P, align(P["N"], V)); z, s = to_zeros(P, X[:20])
    return P, np.mean(agreement(P, E) <= 0), z[s < 1e-6][:3]


def roll(q=12000, sg=0.008, s=3):
    r = np.random.default_rng(s); t = np.pi * np.sqrt(2.25 + 18 * r.uniform(0, 1, q)); y = r.uniform(0, 1.4, q)
    return np.c_[t * np.cos(t) / 15, y, t * np.sin(t) / 15] + sg * r.normal(size=(q, 3))


def mobius(u, v):
    return np.stack([(1 + v * np.cos(u / 2)) * np.cos(u), (1 + v * np.cos(u / 2)) * np.sin(u), v * np.sin(u / 2)], 1)


if "plane" in parts:
    f = lambda x: np.array([(x[0]**2 + x[1]**2)**0.5 * 1.0 - 1 - 0.25 * np.cos(3 * np.arctan2(x[1], x[0]))]); h = 0.21; o = np.array([0.03, 0.05])
    g = lambda v: f(np.array(v) * h + o); s = [(int(a), 0) for a in range(9)]; i = [g(v)[0] < 0 for v in s].index(False); V, A = continuation(g, (s[i - 1], s[i]))
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3)); a = ax[0]; t = np.linspace(0, two_pi, 500); c = (1 + 0.25 * np.cos(3 * t)); a.plot(c * np.cos(t), c * np.sin(t), c="0.6", lw=2.2)
    for j in range(-8, 9):
        L = np.array([[j, -8], [j, 8]]) * h + o; a.plot(*L.T, c="0.8", lw=0.4); a.plot(*(L - o)[:, ::-1].T + o[:, None], c="0.8", lw=0.4)
    for j in range(-16, 17):
        p, q = max(-8, -8 + j), min(8, 8 + j); L = np.array([[p, p - j], [q, q - j]]) * h + o; a.plot(*L.T, c="0.8", lw=0.4)
    for C, T in A.items():
        a.fill(*(np.array(C) * h + o).T, color="#dbe9f4", lw=0); L = np.array([V[t] for t in T]) * h + o; a.plot(*L.T, c=colors[1], lw=1.1, zorder=3)
    print("plane curve: %d vertices, %d triangles crossed, of %d in the box" % (len(V), len(A), 2 * 16**2))
    r = np.random.default_rng(4); t = r.uniform(0, two_pi, 260); c = 1 + 0.25 * np.cos(3 * t); X = np.c_[c * np.cos(t), c * np.sin(t)] + 0.05 * r.normal(size=(260, 2)); S = np.array([[V[p] for p in T] for T in A.values()]) * h + o; d = S[:, 1] - S[:, 0]
    u = np.clip(np.einsum("qen,en->qe", X[:, None] - S[None, :, 0], d) / np.sum(d * d, 1), 0, 1); y = S[None, :, 0] + u[..., None] * d; k = np.argmin(np.sum((y - X[:, None])**2, 2), 1); y = y[np.arange(260), k]; b = ax[1]
    for e in S:
        b.plot(*e.T, c=colors[1], lw=1.1)
    b.plot(*np.stack([X, y, X * np.nan], 1).reshape(-1, 2).T, c="0.5", lw=0.6); b.plot(*X.T, ".", c="k", ms=3); b.plot(*y.T, ".", c=colors[0], ms=3); b.set(xlim=(0.1, 1.35), ylim=(-0.65, 0.6)); a.set(xlim=(-1.4, 1.5), ylim=(-1.45, 1.45))
    for z in ax:
        z.set(xticks=[], yticks=[], aspect="equal"); [w.set(visible=True, lw=0.4, color="0.6") for w in z.spines.values()]
    fig.savefig(root / "Figures/plane_mesh.pdf"); plt.close()

if "order" in parts:
    for h in (0.4, 0.2, 0.1, 0.05):
        M = Mesh(exact, 4, 2, h); C = M.traverse(np.array([[1.0, 0, radius, 0]])); d = torus_distance(C["P"]); T = triangles(C)[0]
        print("exact torus, h=%g: cells %s, V-E+F=%d, defects %s; mean error %.5f, maximum %.5f; area %.3f of %.3f; tested %d; in the box %.2e" % (h, C["num"], euler(C), boundary(C), rms(d), d.max(), area(T).sum(), 4 * np.pi**2 * radius, M.tested, 50 * (2.4 / h)**2 * (1.6 / h)**2), flush=True)

file = root / "Code/data/window.json"
if "window" in parts:
    for sg in nums or (0.005, 0.01, 0.02, 0.04, 0.08):
        r = np.random.default_rng(1); X = torus(r.uniform(0, two_pi, (20000, 2))) + sg * r.normal(size=(20000, 4))
        for h in (0.6, 0.4, 0.3, 0.2, 0.14, 0.1):
            P, v, z = function(X, 2, h); C = Mesh(lambda x: F(P, x), 4, 2, h / 2).traverse(z); d = torus_distance(C["P"]); T = triangles(C)[0]; b = boundary(C); right = euler(C) == 0 and b == (0, 0) and components(C) == 1
            x = X[:3000]; y = project(x, T)[0]; (u, w), (u2, w2) = angles(x), angles(y); g = lambda a: (a + np.pi) % two_pi - np.pi; tang = np.hypot(g(u - u2), radius * g(w - w2))
            L = dict(sigma=sg, h=h, num=C["num"], chi=euler(C), defects=b, right=bool(right), rms=rms(d), maximum=d.max(), data=rms(torus_distance(x)), projected=rms(torus_distance(y)), tangent=rms(tang), violating=v)
            D = json.loads(file.read_text()) if file.exists() else {}; D["%g %g" % (sg, h)] = L; file.write_text(json.dumps(D, indent=0)); print(L, flush=True)

if "window_figure" in parts:
    from scipy.optimize import least_squares
    D = [d for d in json.loads(file.read_text()).values()]; B = [d for d in D if d["right"]]; h, s, e = (np.array([d[k] for d in B]) for k in ("h", "sigma", "rms")); mod = lambda p, h, s: np.exp(p[0]) * h**2 + np.exp(p[1]) * s / np.sqrt(20000 * h**2)
    p = least_squares(lambda p: np.log(mod(p, h, s) / e), [-3, 2]).x; print("model: a=%.3f b=%.2f; largest ratio between model and error %.2f" % (*np.exp(p), np.exp(np.abs(np.log(mod(p, h, s) / e)).max())))
    fig, a = plt.subplots(figsize=(3.6, 2.4)); hh = np.geomspace(0.09, 0.45, 60)
    for sg, color in zip((0.005, 0.01, 0.02, 0.04, 0.08), plt.get_cmap("viridis")(np.linspace(0, 0.85, 5))):
        L = sorted((d["h"], min(d["rms"], 0.4), d["right"]) for d in D if d["sigma"] == sg); a.plot(hh, mod(p, hh, sg), c=color, lw=0.8); print("sigma %g: optimal h of the model %.3f" % (sg, (np.exp(p[1] - p[0]) * sg / 2 / 20000**0.5)**(1 / 3)))
        a.plot(*np.array([q[:2] for q in L if q[2]]).T, "o", ms=3.5, c=color, label="%g" % sg); w = np.array([q[:2] for q in L if not q[2]]).reshape(-1, 2); a.plot(*w.T, "x", ms=5, c=color)
    a.set(xscale="log", yscale="log", xlabel="$h$", ylabel="mean error", xticks=[0.1, 0.14, 0.2, 0.3, 0.4, 0.6]); a.minorticks_off(); a.xaxis.set_major_formatter(lambda x, _: "%g" % x); a.legend(title=r"$\sigma$", fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5)); fig.savefig(root / "Figures/window.pdf"); plt.close()

if "surfaces" in parts:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    X = roll()
    for h in (0.1, 0.15, 0.2, 0.25, 0.3):
        P, v, z = function(X, 2, h); C = Mesh(lambda x: F(P, x), 3, 1, min(h / 2, 0.08)).traverse(z); D = trim(C, cKDTree(X).query(C["P"])[0] < 0.05); print("roll, h=%g, diameter of the supports %.2f: %s, V-E+F=%d, components %d, boundary curves %d; violating %.3f" % (h, 2 * P["R"], D["num"], euler(D), components(D), boundary_curves(D), v)); kept = D if h == 0.15 else (kept if h > 0.15 else None)
    print("area of the roll: %.3f" % area(triangles(kept)[0]).sum())
    r = np.random.default_rng(2); Y = mobius(r.uniform(0, two_pi, 20000), r.uniform(-0.4, 0.4, 20000))

    f = lambda x: section(P, x, True)
    for name in ("with bases", "no bases"):
        P, v, z = function(Y, 2, 0.2); M = Mesh(lambda x: F(P, x), 3, 1, 0.07) if name == "with bases" else Mesh(f, 3, 1, 0.07, True)
        C = M.traverse(z); D = trim(C, cKDTree(Y).query(C["P"])[0] < 0.05); print("Möbius,", name, D["num"], "V-E+F=%d, components %d, boundary curves %d" % (euler(D), components(D), boundary_curves(D)))
    u, w = r.uniform(0, two_pi, (2, 20000)); Z = np.stack([(1 + 0.5 * np.cos(w)) * np.cos(u), (1 + 0.5 * np.cos(w)) * np.sin(u), 0.5 * np.sin(w) * np.cos(u / 2), 0.5 * np.sin(w) * np.sin(u / 2)], 1)
    P = build(Z, 2, 0.2); z, s, _ = section_to_zeros(P, Z[:20]); C = Mesh(lambda x: section(P, x, True), 4, 2, 0.1, True).traverse(z[s < 1e-6][:3]); print("Klein, no bases:", C["num"], "V-E+F=%d, defects %s" % (euler(C), boundary(C)))
    P, v, z = function(Y, 2, 0.2); fig = plt.figure(figsize=(4.8, 2.1))
    for j, (S, color, view, axis) in enumerate(((kept, "#e8a33d", (12, -78), (0, 2, 1)), (D, "#7fb2d9", (48, -60), (0, 1, 2)))):
        a = fig.add_subplot(1, 2, j + 1, projection="3d"); T = triangles(S)[0]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30; light = 0.45 + 0.55 * np.abs(n @ np.array([0.45, -0.35, 0.82])); c = np.array(matplotlib.colors.to_rgb(color)) * light[:, None]
        a.add_collection3d(Poly3DCollection(T, facecolors=c, edgecolors=c, linewidths=0.05, rasterized=True)); q = T.reshape(-1, 3); b, e = q.min(0), q.max(0); a.set(xlim=(b[0], e[0]), ylim=(b[1], e[1]), zlim=(b[2], e[2])); a.set_box_aspect(e - b, zoom=1.25); a.view_init(*view); a.set_axis_off()
    fig.savefig(root / "Figures/data_meshes.pdf"); plt.close()

if "exercises" in parts:
    sphere = lambda x: np.sum(x**2, 1, keepdims=True) - 1
    for h in (0.4, 0.2, 0.1, 0.05):
        C = Mesh(sphere, 3, 1, h).traverse(np.array([[1.0, 0, 0]])); d = np.abs(np.linalg.norm(C["P"], axis=1) - 1); print("sphere, h=%g:" % h, C["num"], "V-E+F=%d, mean error %.5f, area %.4f of %.4f" % (euler(C), rms(d), area(triangles(C)[0]).sum(), 4 * np.pi))
    # two spheres: the continuation only finds the component where it starts
    both = lambda x: (np.sum((x - [1.5, 0, 0])**2, 1, keepdims=True) - 1) * (np.sum((x + [1.5, 0, 0])**2, 1, keepdims=True) - 1)
    for p in ([[2.5, 0, 0]], [[2.5, 0, 0], [-2.5, 0, 0]]):
        C = Mesh(both, 3, 1, 0.2).traverse(np.array(p)); print("two spheres, %d starting points: V-E+F=%d, components %d" % (len(p), euler(C), components(C)))
