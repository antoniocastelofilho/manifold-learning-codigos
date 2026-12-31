"""Capítulo 1: as distâncias nos dados e nos dados embaralhados (Tabela 1.3)."""
from pathlib import Path
import sys
codigos = Path(__file__).resolve().parents[1] / "Codigos"
sys.path.insert(0, str(codigos / "python"))
import numpy as np
from imagens_rotacao import imagens_rotacao
from distancias import distancias
from resumo_distancias import resumo_distancias
from embaralha import embaralha

rng = np.random.default_rng(1)
ang = np.sort(rng.uniform(0, 2 * np.pi, 720))
imagens = imagens_rotacao(ang)
imagens = imagens + 0.01 * rng.normal(size=imagens.shape)
arquivo = np.load(codigos / "dados" / "digitos.npz")
digitos, classe = arquivo["X"].astype(float), arquivo["y"]

print("                             variação   vizinho")
for nome, X in (("imagens em rotação", imagens), ("algarismos manuscritos", digitos)):
    print("%-28s %.3f      %.3f" % (nome, *resumo_distancias(distancias(X))))
    print("%-28s %.3f      %.3f" % ("  embaralhados", *resumo_distancias(distancias(embaralha(X, rng)))))

D = distancias(digitos)
np.fill_diagonal(D, np.inf)
iguais = np.sum(classe[D.argmin(axis=1)] == classe)
print("o vizinho mais próximo é o mesmo algarismo em %d dos %d casos" % (iguais, len(classe)))
