"""Capítulo 3: dimensão das imagens em rotação e do rolo suíço em várias escalas."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from imagens_rotacao import imagens_rotacao
from rolo_suico import rolo_suico
from distancias import distancias
from dimensao_pca import dimensao_pca
from dimensao_distancias import dimensao_distancias

rng = np.random.default_rng(1)
imagens = imagens_rotacao(np.sort(rng.uniform(0, 2 * np.pi, 720)))
imagens = imagens + 0.01 * rng.normal(size=imagens.shape)
rolo = rolo_suico(2000, np.random.default_rng(2))[0]

for nome, X, m in (("imagens em rotação", imagens, 1), ("rolo suíço, sem ruído", rolo, 2)):
    D = distancias(X)
    print("%s (dimensão %d)" % (nome, m))
    print("   K   PCA local   distâncias")
    for K in (10, 20, 40, 80):
        d = dimensao_pca(X, D, K, range(0, len(X), 20))
        print("%4d   %d           %.1f" % (K, np.bincount(d).argmax(), dimensao_distancias(D, K)))
