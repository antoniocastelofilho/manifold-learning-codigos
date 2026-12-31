"""Capítulo 12: de uma série com dois ritmos ao toro, com a função que junta todos os passos do livro."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from atrasos import atrasos
from malha import bordo, componentes, euler
from orientavel import orientavel
from roteiro import roteiro
from superficie import indexada

g = np.random.default_rng(5)
t = 0.1 * np.arange(20099)
x = np.cos(t) + 0.6 * np.cos(np.sqrt(2) * t + 1)
x = x + 0.3 * g.normal(size=len(t))
X = atrasos(x, 100, 1) / np.sqrt(50)
print("tabela de atrasos: %d linhas, %d colunas" % X.shape)

C, Z, ruim = roteiro(X, 4, 2, 0.3)
print("pares de bases em contradição: %.2f%%" % (100 * ruim))
print("vértices, arestas e polígonos:", *C["num"])
print("V - E + F = %d; arestas com erro: %d; arestas do bordo: %d; pedaços: %d" % (euler(C), *bordo(C), componentes(C)))
print("orientável:", "sim" if orientavel(indexada(C)[1]) else "não")
