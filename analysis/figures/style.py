"""Shared look for the IJCARS V3 figure set.

Springer artwork widths: 84 mm (single column) and 174 mm (double column).
Text is set at 7-9 pt at final size in an Arial-metric sans (Liberation Sans).
Encoding families carry hue (validated, all-pairs, light surface); members of a family
are told apart by marker shape, and every chart also has a legend or direct labels.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
W2, W1 = 174 * MM, 84 * MM          # double / single column width in inches

INK = "#1d1d1b"        # primary text
INK2 = "#52514e"       # secondary text
MUTED = "#8a8984"      # tertiary text, reference marks
GRID = "#e6e5e0"       # hairline grid / axes
SURF = "#ffffff"

# Encoding families (reference palette, validated --pairs all, light): blue, aqua, orange
FAM = {"amp": "#2a78d6", "angle": "#1baf7a", "native": "#eb6834"}
FAM_DARK = {"amp": "#1c5cab", "angle": "#0f7a55", "native": "#b4481c"}  # darker steps for strokes only
ARM_FAM = ["amp", "amp", "angle", "native", "native"]
ARM_COL = [FAM[f] for f in ARM_FAM]
ARM_MK = ["o", "s", "D", "^", "v"]
ARM_LABEL = ["PCA16-amplitude", "PCA32-amplitude", "PCA8-angle", "QPIE-style", "FRQI"]
ARM_SHORT = ["PCA16-amp", "PCA32-amp", "PCA8-angle", "QPIE-style", "FRQI"]
SVM_COL, LR_COL = INK, MUTED

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#b9b8b2",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": SURF, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "lines.solid_capstyle": "round",
})

OUT_ROOT = Path(__file__).resolve().parents[2] / "figures"
OUT = OUT_ROOT / "paper"
OUT_SUPP = OUT_ROOT / "supplementary"
OUT_EXTRA = OUT_ROOT / "extra"          # figures that are not part of the article or the SI
for _d in (OUT, OUT_SUPP, OUT_EXTRA):
    _d.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    out = OUT_SUPP if name.startswith("FigS") else OUT_EXTRA if name.startswith("Extra") else OUT
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def panel_label(fig_or_ax, x, y, s, transform=None, **kw):
    t = transform if transform is not None else fig_or_ax.transAxes
    fig_or_ax.text(x, y, s, transform=t, fontsize=9, fontweight="bold", ha="left", va="top", **kw)


def hairline_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
