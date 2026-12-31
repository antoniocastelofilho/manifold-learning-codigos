"""Capítulo 9: os números de Betti de um toro e o laço que aparece em uma nuvem de pontos."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from distancias import distancias
from homologia import betti, reduz, rips
from malha import Malha, euler
from topologia import faces


def equacao(x):
    """As duas equações do toro de raios 1 e 0,6 em R^4."""
    return np.column_stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36])


C = Malha(equacao, 4, 2, 0.2).percorre(np.array([[1.0, 0, 0.6, 0]]))
print("toro de R^4: %d células, característica %d, números de Betti %s" % (sum(C["num"]), euler(C), betti(*faces(C))))

rng = np.random.default_rng(1)
t = rng.uniform(0, 2 * np.pi, 80)
X = np.column_stack([np.cos(t), np.sin(t)]) + 0.05 * rng.normal(size=(80, 2))
F, escala, dim = rips(distancias(X), 2.0)
pares = reduz(F)[0]
lacos = sorted(((escala[j] - escala[i], escala[i], escala[j]) for i, j in pares.items() if dim[i] == 1), reverse=True)
print("80 pontos em volta de uma circunferência: %d células" % len(F))
for duracao, nasce, morre in [l for l in lacos if l[0] > 0.05]:
    print("   laço que nasce em %.2f e morre em %.2f" % (nasce, morre))
