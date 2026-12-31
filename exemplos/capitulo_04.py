"""Capítulo 4: o rolo suíço desenrolado pelos métodos espectrais."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from rolo_suico import rolo_suico
from distancias import distancias
from grafo import grafo
from isomap import isomap
from laplaciano import laplaciano
from lle import matriz_lle, menores
from ltsa import matriz_ltsa
from pca import pca

X, t, y = rolo_suico(1000, np.random.default_rng(2))
folha = np.column_stack([0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)), y])
folha = folha - folha.mean(axis=0)
D = distancias(X)
K = 10
W = np.isfinite(grafo(D, K)).astype(float)


def ajuste(Z):
    """Fração da variância das coordenadas da folha explicada
    por uma função afim do mapa Z, na pior das duas."""
    A = np.column_stack([np.ones(len(Z)), Z])
    E = folha - A @ np.linalg.lstsq(A, folha, rcond=None)[0]
    return (1 - np.sum(E**2, axis=0) / np.sum(folha**2, axis=0)).min()


mapas = (("PCA", pca(X, 2)[2]),
         ("Isomap", isomap(D, K, 2)[0]),
         ("LLE", menores(matriz_lle(X, D, K), 2)[0]),
         ("LTSA", menores(matriz_ltsa(X, D, K, 2), 2)[0]),
         ("laplaciano, d=2", laplaciano(W, 2)[0]),
         ("laplaciano, d=8", laplaciano(W, 8)[0]))
print("rolo suíço com %d pontos e K = %d vizinhos (1 é a folha perfeita)" % (len(X), K))
for nome, Z in mapas:
    print("%-16s %.3f" % (nome, ajuste(Z)))
