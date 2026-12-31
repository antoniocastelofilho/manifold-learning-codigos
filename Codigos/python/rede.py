"""Rede de camadas densas com tanh, treinada por Adam, só com NumPy.

    r = cria([6, 96, 96, 4], semente)     pesos de cada camada
    treina(r, x, y, passos)               mínimos quadrados em lotes; altera r
    avalia_rede(r, x, derivada=True)      valores e jacobianas"""
import numpy as np


def cria(camadas, semente=0):
    g = np.random.default_rng(semente)
    return [[(g.normal(size=(a, b)) / np.sqrt(a)).astype(np.float32), g.uniform(-1, 1, b).astype(np.float32)]
            for a, b in zip(camadas[:-1], camadas[1:])]


def avalia_rede(r, x, derivada=False):
    z, D = x, None
    for l, (W, b) in enumerate(r):
        z = z @ W + b
        if derivada:
            D = np.tile(W, (len(x), 1, 1)) if l == 0 else D @ W
        if l < len(r) - 1:
            z = np.tanh(z)
            if derivada:
                D = D * (1 - z * z)[:, None]
    return (z, D.transpose(0, 2, 1)) if derivada else z


def treina(r, x, y, passos=5000, lote=1024, taxa=3e-3, semente=0):
    g = np.random.default_rng(semente)
    x, y = x.astype(np.float32), y.astype(np.float32)
    m = [[np.zeros_like(p), np.zeros_like(p)] for c in r for p in c]
    erro = []
    for t in range(1, passos + 1):
        i = g.integers(len(x), size=lote)
        z = [x[i]]
        for l, (W, b) in enumerate(r):
            u = z[-1] @ W + b
            z.append(np.tanh(u) if l < len(r) - 1 else u)
        d = 2 * (z[-1] - y[i]) / lote
        erro.append(np.mean(np.sum((z[-1] - y[i])**2, 1)))
        grad = []
        for l in range(len(r) - 1, -1, -1):
            grad = [z[l].T @ d, d.sum(0)] + grad
            if l:
                d = (d @ r[l][0].T) * (1 - z[l]**2)
        a = taxa * 0.5 * (1 + np.cos(np.pi * t / passos)) + 1e-6
        for p, q, s in zip([p for c in r for p in c], grad, m):
            s[0] += 0.1 * (q - s[0])
            s[1] += 0.001 * (q * q - s[1])
            p -= (a / (1 - 0.9**t) * s[0] / (np.sqrt(s[1] / (1 - 0.999**t)) + 1e-8)).astype(np.float32)
    return np.sqrt(np.mean(erro[-200:]))
