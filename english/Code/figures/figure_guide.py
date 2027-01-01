"""Draws the map of the chapters of the reading guide."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42})
root = Path(__file__).resolve().parents[2]
names = {
    1: "The data", 2: "Linear reduction", 3: "The manifold\nhypothesis",
    4: "Spectral methods", 5: "Visualization", 6: "Curves and surfaces",
    7: "Any codimension", 8: "From equation\nto complex", 9: "Topology",
    10: "Analysis", 11: "High dimension", 12: "Applications"}
groups = [((1, 2, 3, 4, 5), "#0072B2", "summarize"), ((6, 7, 8), "#B85C00", "reconstruct"),
          ((9, 10), "#007A5A", "use the complex"), ((11, 12), "#555555", "go further")]
x = {4: 0.8, 5: 0.66, 10: 0.8, 11: 4.2}; row = {1: 0, 2: 1, 3: 2, 4: 3, 6: 3, 5: 4, 7: 4, 8: 5, 9: 6, 10: 6, 11: 6, 12: 7}
P = {c: (x.get(c, 2.5), -0.68 * row[c]) for c in names}
L = {c: 0.56 if c == 5 else 0.7 for c in names}; A = 0.21

fig = plt.figure(figsize=(5, 5.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 5), ylim=(-5.12, 0.28)); ax.axis("off")


def arrow(p, q, solid=True):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", lw=1.1 if solid else 0.9, color="0.2" if solid else "0.45",
                                          ls="-" if solid else (0, (4, 2.5)), shrinkA=1, shrinkB=1))


def down(a, b, solid=True, da=0, db=0):
    arrow((P[a][0] + da, P[a][1] - A), (P[b][0] + db, P[b][1] + A), solid)


for a, b in ((1, 2), (2, 3), (3, 6), (6, 7), (7, 8), (8, 9)):
    down(a, b)
down(3, 4, da=-0.5, db=0.3); down(4, 5, da=P[5][0] - P[4][0]); down(8, 10, da=-0.5, db=0.3); down(8, 11, da=0.5, db=-0.3); down(11, 12, da=-0.3, db=0.5)
down(4, 10, False, da=0.56, db=0.56); down(10, 12, False, da=0.3, db=-0.5); down(9, 12, False)
arrow((P[4][0] + L[4], P[4][1] - 0.12), (P[7][0] - L[7], P[7][1] + 0.08), False); arrow((P[9][0] + L[9], P[9][1]), (P[11][0] - L[11], P[11][1]), False)
for chapters, color, text in groups:
    for c in chapters:
        ax.add_patch(FancyBboxPatch((P[c][0] - L[c], P[c][1] - A), 2 * L[c], 2 * A, boxstyle="round,pad=0,rounding_size=0.06", fc=matplotlib.colors.to_rgba(color, 0.10), ec=color, lw=1))
        ax.text(P[c][0] - L[c] + 0.13, P[c][1], str(c), ha="center", va="center", color=color, fontsize=10.5, weight="bold")
        ax.text(P[c][0] + 0.12, P[c][1], names[c], ha="center", va="center", fontsize=8.2, linespacing=0.95)
for i, (chapters, color, text) in enumerate(groups):
    y = 0.02 - 0.2 * i; ax.add_patch(FancyBboxPatch((3.72, y - 0.05), 0.2, 0.1, boxstyle="round,pad=0,rounding_size=0.03", fc=matplotlib.colors.to_rgba(color, 0.10), ec=color, lw=1)); ax.text(4.02, y, text, va="center", fontsize=8.2)
fig.savefig(root / "Figures/guide.pdf")
