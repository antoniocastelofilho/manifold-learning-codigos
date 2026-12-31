"""Capítulo 11: uma esfera escondida em R^32. Primeiro a PCA, depois a reconstrução em bloco e a correção."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from codimensao import F
from corrige import corrige
from paralelo import monta_lote, alinha_niveis

rng = np.random.default_rng(3)
Y = rng.normal(size=(10000, 3))
Y /= np.linalg.norm(Y, axis=1)[:, None]
Q = np.linalg.qr(rng.normal(size=(32, 32)))[0][:, :3]      # três direções ortonormais de R^32
X = Y @ Q.T + 0.02 * rng.normal(size=(10000, 32))


def distancia(x):
    """Distância quadrática média à esfera exata, em R^32."""
    y = x @ Q
    fora = np.linalg.norm(x - y @ Q.T, axis=1)
    return np.sqrt(np.mean((np.linalg.norm(y, axis=1) - 1)**2 + fora**2))


mu = X.mean(axis=0)
w, V = np.linalg.eigh(np.cov(X.T))
w, V = w[::-1], V[:, ::-1]
print("maiores variâncias da PCA:", " ".join("%.4f" % a for a in w[:5]))
V = V[:, :3]
Z = (X - mu) @ V                                           # os dados em 3 coordenadas
P, niveis, _ = alinha_niveis(monta_lote(Z, 2, 0.25))
print("%d suportes, alinhados em %d níveis" % (len(P["c"]), niveis))
z = corrige(lambda x: F(P, x, True), Z[:2000])             # leva dados aos zeros de F
print("distância à esfera: dados em R^32 %.4f; depois da PCA %.4f; nos zeros de F %.4f" % (
    distancia(X), distancia(Z @ V.T + mu), distancia(z @ V.T + mu)))
print("maior |F| depois de dois passos: %.1e" % np.abs(F(P, z)).max())
