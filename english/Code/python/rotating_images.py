import numpy as np


def rotating_images(ang, p=32, edge=0.05):
    """p x p images of a letter L rotated by the angles ang,
    in radians, one per row. The tones go from 0 to 1."""
    s = (np.arange(p) - (p - 1) / 2) / (p / 2)
    x, y = np.meshgrid(s, -s)
    step = lambda u: 0.5 * (1 + np.tanh(u / edge))
    band = lambda u, a, b: step(u - a) * step(b - u)
    X = np.empty((len(ang), p * p))
    for i, t in enumerate(ang):
        u = np.cos(t) * x + np.sin(t) * y
        v = -np.sin(t) * x + np.cos(t) * y
        stem = band(u, -0.35, -0.05) * band(v, -0.6, 0.6)
        foot = band(u, -0.35, 0.45) * band(v, -0.6, -0.3)
        X[i] = np.maximum(stem, foot).ravel()
    return X
