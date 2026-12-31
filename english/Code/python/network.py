"""Network of dense layers with tanh, trained by Adam, with NumPy only.

    r = create([6, 96, 96, 4], seed)           weights of each layer
    train(r, x, y, steps)                      least squares in batches; changes r
    evaluate_network(r, x, derivative=True)    values and Jacobians"""
import numpy as np


def create(layers, seed=0):
    g = np.random.default_rng(seed)
    return [[(g.normal(size=(a, b)) / np.sqrt(a)).astype(np.float32), g.uniform(-1, 1, b).astype(np.float32)]
            for a, b in zip(layers[:-1], layers[1:])]


def evaluate_network(r, x, derivative=False):
    z, D = x, None
    for l, (W, b) in enumerate(r):
        z = z @ W + b
        if derivative:
            D = np.tile(W, (len(x), 1, 1)) if l == 0 else D @ W
        if l < len(r) - 1:
            z = np.tanh(z)
            if derivative:
                D = D * (1 - z * z)[:, None]
    return (z, D.transpose(0, 2, 1)) if derivative else z


def train(r, x, y, steps=5000, batch=1024, rate=3e-3, seed=0):
    g = np.random.default_rng(seed)
    x, y = x.astype(np.float32), y.astype(np.float32)
    m = [[np.zeros_like(p), np.zeros_like(p)] for c in r for p in c]
    error = []
    for t in range(1, steps + 1):
        i = g.integers(len(x), size=batch)
        z = [x[i]]
        for l, (W, b) in enumerate(r):
            u = z[-1] @ W + b
            z.append(np.tanh(u) if l < len(r) - 1 else u)
        d = 2 * (z[-1] - y[i]) / batch
        error.append(np.mean(np.sum((z[-1] - y[i])**2, 1)))
        grad = []
        for l in range(len(r) - 1, -1, -1):
            grad = [z[l].T @ d, d.sum(0)] + grad
            if l:
                d = (d @ r[l][0].T) * (1 - z[l]**2)
        a = rate * 0.5 * (1 + np.cos(np.pi * t / steps)) + 1e-6
        for p, q, s in zip([p for c in r for p in c], grad, m):
            s[0] += 0.1 * (q - s[0])
            s[1] += 0.001 * (q * q - s[1])
            p -= (a / (1 - 0.9**t) * s[0] / (np.sqrt(s[1] / (1 - 0.999**t)) + 1e-8)).astype(np.float32)
    return np.sqrt(np.mean(error[-200:]))
