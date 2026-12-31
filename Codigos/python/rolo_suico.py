import numpy as np


def rolo_suico(q, rng):
    """q pontos do rolo suíço e os seus parâmetros: o ângulo t
    e a altura y. A densidade é uniforme em relação à área."""
    a, b = 1.5 * np.pi, 4.5 * np.pi
    s = lambda t: 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))
    malha = np.linspace(a, b, 2001)
    t = np.interp(rng.uniform(s(a), s(b), q), s(malha), malha)
    y = rng.uniform(0, 20, q)
    return np.column_stack([t * np.cos(t), y, t * np.sin(t)]), t, y
