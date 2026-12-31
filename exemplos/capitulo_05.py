"""Capítulo 5: PCA e t-SNE de 600 algarismos, com a confiabilidade e a continuidade."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from distancias import distancias
from pca import pca
from afinidades import afinidades
from tsne import tsne
from confianca import confianca

arquivo = np.load(codigos / "dados" / "digitos.npz")
X, classe = arquivo["X"][:600].astype(float), arquivo["y"][:600]
D = distancias(X)
Z = pca(X, 2)[2]
mapas = (("PCA", Z),
         ("t-SNE", tsne(afinidades(D, 30), 1e-4 * Z / Z[:, 0].std())))

print("        confiabilidade   continuidade   acerto do vizinho")
for nome, mapa in mapas:
    E = distancias(mapa)
    T, C = confianca(D, E, 10)
    np.fill_diagonal(E, np.inf)
    acerto = np.mean(classe[E.argmin(axis=1)] == classe)
    print("%-8s   %.3f            %.3f            %.3f" % (nome, T, C, acerto))
