"""Capítulo 2: componentes principais dos algarismos (Tabela 2.2) e do rolo suíço."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from distancias import distancias
from pca import pca
from mds import mds
from rolo_suico import rolo_suico

arquivo = np.load(codigos / "dados" / "digitos.npz")
digitos, classe = arquivo["X"].astype(float), arquivo["y"]
Z, s = pca(digitos, 64)[2:]
print("algarismos: variância e acerto do vizinho mais próximo com d coordenadas")
print("   d   variância   acerto")
for d in (1, 2, 3, 5, 10, 20, 30, 64):
    D = distancias(Z[:, :d])
    np.fill_diagonal(D, np.inf)
    acerto = np.mean(classe[D.argmin(axis=1)] == classe)
    print("%4d   %.2f        %.3f" % (d, np.sum(s[:d]**2) / np.sum(s**2), acerto))

X, t, y = rolo_suico(500, np.random.default_rng(2))
s = pca(X, 2)[3]
print("rolo suíço: fração da variância de cada componente:", (s**2 / np.sum(s**2)).round(2))
diferenca = np.abs(np.abs(mds(distancias(X), 2)) - np.abs(pca(X, 2)[2])).max()
print("rolo suíço: maior diferença entre MDS e PCA, a menos de sinais: %.0e" % diferenca)
