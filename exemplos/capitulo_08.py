"""Capítulo 8: do toro de R^4 ao complexo, primeiro pela equação e depois pelos dados."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from alinha import alinha
from codimensao import monta, sobrepostos, gira, F, leva
from continua import continua, zero
from malha import Malha, euler, componentes


def equacao(x):
    """As duas equações do toro de raios 1 e 0,6, em cada linha de x."""
    return np.column_stack([x[:, 0]**2 + x[:, 1]**2 - 1, x[:, 2]**2 + x[:, 3]**2 - 0.36])


def mostra(nome, C):
    print("%-32s %6d %8d %9d   %6d  %6d" % (nome, *C["num"], euler(C), componentes(C)))


# o código do livro, no plano: uma circunferência
h, desloca = 0.2, np.array([0.03, 0.05])
f = lambda v: np.array([np.sum((np.array(v) * h + desloca)**2) - 1])
S = next(((i, 0), (i + 1, 0)) for i in range(9) if zero(f, ((i, 0), (i + 1, 0))) is not None)
V, A = continua(f, S)
print("circunferência: %d vértices e %d arestas" % (len(V), len(A)))

print("%-32s vértices  arestas  polígonos  V-E+F  componentes" % "toro de R^4")
mostra("pela equação", Malha(equacao, 4, 2, 0.2).percorre(np.array([[1.0, 0, 0.6, 0]])))

rng = np.random.default_rng(1)
t = rng.uniform(0, 2 * np.pi, (10000, 2))
X = np.column_stack([np.cos(t[:, 0]), np.sin(t[:, 0]), 0.6 * np.cos(t[:, 1]), 0.6 * np.sin(t[:, 1])])
X = X + 0.01 * rng.normal(size=X.shape)
P = monta(X, 2, 0.4)
P = gira(P, alinha(P["N"], sobrepostos(P)[1]))
z, resto = leva(P, X[:20])
mostra("por 10000 dados com ruído", Malha(lambda x: F(P, x), 4, 2, 0.2).percorre(z[resto < 1e-6][:3]))
