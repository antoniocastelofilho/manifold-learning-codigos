"""Capítulo 6: uma curva fechada reconstruída a partir de pontos com ruído."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from distancias import distancias
from normais import normais
from particao import ajusta, avalia


def raio(t):
    return 1 + 0.25 * np.cos(3 * t)


rng = np.random.default_rng(0)
t = rng.uniform(0, 2 * np.pi, 1000)
X = raio(t)[:, None] * np.column_stack([np.cos(t), np.sin(t)])
X = X + 0.005 * rng.normal(size=X.shape)
N = normais(X, np.argsort(distancias(X), axis=1)[:, :15])

print("O contorno F = 0 comparado com a curva r = 1 + cos(3t)/4")
print("   h   funções locais   erro médio")
a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
direcao = np.column_stack([np.cos(a), np.sin(a)])
for h in (0.4, 0.2, 0.1):
    centros = (np.unique(np.floor(X / h), axis=0) + 0.5) * h
    F = [ajusta(X, N, c, 0.75 * np.sqrt(2) * h, 2) for c in centros]
    baixo, alto = raio(a) - 0.05, raio(a) + 0.05
    sinal = np.sign(avalia(F, alto[:, None] * direcao))
    for _ in range(30):                    # bisseção em cada direção
        meio = (baixo + alto) / 2
        fora = np.sign(avalia(F, meio[:, None] * direcao)) == sinal
        alto, baixo = np.where(fora, meio, alto), np.where(fora, baixo, meio)
    erro = np.sqrt(np.mean((meio - raio(a))**2))
    print("%.2f        %3d          %.4f" % (h, len(F), erro))
