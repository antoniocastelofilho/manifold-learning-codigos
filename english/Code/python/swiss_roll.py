import numpy as np


def swiss_roll(q, rng):
    """q points of the Swiss roll and their parameters: the angle t
    and the height y. The density is uniform with respect to area."""
    a, b = 1.5 * np.pi, 4.5 * np.pi
    s = lambda t: 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))
    mesh = np.linspace(a, b, 2001)
    t = np.interp(rng.uniform(s(a), s(b), q), s(mesh), mesh)
    y = rng.uniform(0, 20, q)
    return np.column_stack([t * np.cos(t), y, t * np.sin(t)]), t, y
