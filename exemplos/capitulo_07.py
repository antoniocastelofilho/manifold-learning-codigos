"""Capítulo 7: o toro de R^4, com codimensão 2, reconstruído com bases alinhadas."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from alinha import alinha
from codimensao import monta, sobrepostos, gira, concordancia, leva


def toro(t):
    return np.column_stack([np.cos(t[:, 0]), np.sin(t[:, 0]), np.cos(t[:, 1]), np.sin(t[:, 1])])


def distancia(x):
    """Distância de cada ponto ao toro exato."""
    r = np.linalg.norm(x.reshape(-1, 2, 2), axis=2)
    return np.sqrt(np.sum((r - 1)**2, axis=1))


rng = np.random.default_rng(2)
X = toro(rng.uniform(0, 2 * np.pi, (10000, 2)))
x = toro(rng.uniform(0, 2 * np.pi, (300, 2))) + 0.02 * rng.normal(size=(300, 4))
print("distância média ao toro dos pontos de partida: %.4f" % distancia(x).mean())
print("   h   suportes   pares que violam o alinhamento   distância depois da projeção")
for h in (0.8, 0.4):
    P = monta(X, 2, h)
    E, vizinhos = sobrepostos(P)
    P = gira(P, alinha(P["N"], vizinhos))
    z, resto = leva(P, x)
    chegou = resto < 1e-6                  # os pontos que chegaram a um zero de F
    print("%.1f      %4d              %4.1f%%                         %.4f" % (h, len(P["c"]),
          100 * np.mean(concordancia(P, E) <= 0), distancia(z[chegou]).mean()))
