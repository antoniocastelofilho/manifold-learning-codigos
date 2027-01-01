"""Desenha o mapa dos capítulos do guia de leitura.

Na linha de comando: nada (português, Figuras/guia.pdf) ou en e o nome do arquivo de saída."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42})
ingles = sys.argv[1:2] == ["en"]
saida = sys.argv[2] if ingles else Path(__file__).resolve().parents[2] / "Figuras/guia.pdf"
nomes = {
    1: ("Os dados", "The data"), 2: ("Redução linear", "Linear reduction"), 3: ("A hipótese\nda variedade", "The manifold\nhypothesis"),
    4: ("Métodos espectrais", "Spectral methods"), 5: ("Visualização", "Visualization"), 6: ("Curvas e superfícies", "Curves and surfaces"),
    7: ("Qualquer codimensão", "Any codimension"), 8: ("Da equação\nao complexo", "From equation\nto complex"), 9: ("Topologia", "Topology"),
    10: ("Análise", "Analysis"), 11: ("Dimensão alta", "High dimension"), 12: ("Aplicações", "Applications")}
grupos = [((1, 2, 3, 4, 5), "#0072B2", "resumir", "summarize"), ((6, 7, 8), "#B85C00", "reconstruir", "reconstruct"),
          ((9, 10), "#007A5A", "usar o complexo", "use the complex"), ((11, 12), "#555555", "ir além", "go further")]
x = {4: 0.8, 5: 0.66, 10: 0.8, 11: 4.2}; linha = {1: 0, 2: 1, 3: 2, 4: 3, 6: 3, 5: 4, 7: 4, 8: 5, 9: 6, 10: 6, 11: 6, 12: 7}
P = {c: (x.get(c, 2.5), -0.68 * linha[c]) for c in nomes}
L = {c: 0.56 if c == 5 else 0.7 for c in nomes}; A = 0.21

fig = plt.figure(figsize=(5, 5.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 5), ylim=(-5.12, 0.28)); ax.axis("off")


def seta(p, q, cheia=True):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", lw=1.1 if cheia else 0.9, color="0.2" if cheia else "0.45",
                                          ls="-" if cheia else (0, (4, 2.5)), shrinkA=1, shrinkB=1))


def desce(a, b, cheia=True, da=0, db=0):
    seta((P[a][0] + da, P[a][1] - A), (P[b][0] + db, P[b][1] + A), cheia)


for a, b in ((1, 2), (2, 3), (3, 6), (6, 7), (7, 8), (8, 9)):
    desce(a, b)
desce(3, 4, da=-0.5, db=0.3); desce(4, 5, da=P[5][0] - P[4][0]); desce(8, 10, da=-0.5, db=0.3); desce(8, 11, da=0.5, db=-0.3); desce(11, 12, da=-0.3, db=0.5)
desce(4, 10, False, da=0.56, db=0.56); desce(10, 12, False, da=0.3, db=-0.5); desce(9, 12, False)
seta((P[4][0] + L[4], P[4][1] - 0.12), (P[7][0] - L[7], P[7][1] + 0.08), False); seta((P[9][0] + L[9], P[9][1]), (P[11][0] - L[11], P[11][1]), False)
for caps, cor, pt, en in grupos:
    for c in caps:
        ax.add_patch(FancyBboxPatch((P[c][0] - L[c], P[c][1] - A), 2 * L[c], 2 * A, boxstyle="round,pad=0,rounding_size=0.06", fc=matplotlib.colors.to_rgba(cor, 0.10), ec=cor, lw=1))
        ax.text(P[c][0] - L[c] + 0.13, P[c][1], str(c), ha="center", va="center", color=cor, fontsize=10.5, weight="bold")
        ax.text(P[c][0] + 0.12, P[c][1], nomes[c][ingles], ha="center", va="center", fontsize=8.2, linespacing=0.95)
for i, (caps, cor, pt, en) in enumerate(grupos):
    y = 0.02 - 0.2 * i; ax.add_patch(FancyBboxPatch((3.72, y - 0.05), 0.2, 0.1, boxstyle="round,pad=0,rounding_size=0.03", fc=matplotlib.colors.to_rgba(cor, 0.10), ec=cor, lw=1)); ax.text(4.02, y, (pt, en)[ingles], va="center", fontsize=8.2)
fig.savefig(saida)
