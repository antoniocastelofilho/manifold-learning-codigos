"""Capítulo 10: autovalores do laplaciano e distâncias pelo calor em uma esfera."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from scipy.sparse.linalg import eigsh
from calor import distancia
from cotangentes import cotangentes
from malha import Malha
from superficie import indexada

esfera = lambda x: np.sum(x**2, axis=1, keepdims=True) - 1
P, T = indexada(Malha(esfera, 3, 1, 0.2).percorre(np.array([[1.0, 0, 0]])))
L, M = cotangentes(P, T)
print("esfera: %d vértices, %d triângulos" % (len(P), len(T)))
print("área: %.3f (exata: %.3f)" % (M.diagonal().sum(), 4 * np.pi))

w = np.sort(eigsh(L.tocsc(), 9, M=M.tocsc(), sigma=-0.01, v0=np.ones(len(P)), return_eigenvectors=False))
print("autovalores:", " ".join("%.2f" % abs(a) for a in w))
print("exatos:     ", " ".join("%.2f" % (l * (l + 1)) for l in range(3) for _ in range(2 * l + 1)))

d = distancia(P, T, 0)
U = P / np.linalg.norm(P, axis=1)[:, None]
exata = np.arccos(np.clip(U @ U[0], -1, 1))
print("distâncias a um vértice, pelo calor: erro médio de %.1f%%" % (100 * np.mean(np.abs(d - exata)) / exata.mean()))
