"""Fig. 6 - forest plot of all 24 prespecified paired bootstrap contrasts (native encoding minus
PCA-amplitude), grouped by task, with the estimate and nominal 95% interval printed beside each row."""
import sys
import numpy as np
from scipy import stats
import paper_data as D
from style import plt, MM, W2, INK, INK2, MUTED, GRID, FAM, save

B = D.boot
d = np.array([b[3] for b in B]); lo = np.array([b[4] for b in B]); hi = np.array([b[5] for b in B])
# post hoc Holm adjustment of two-sided paired-bootstrap p-values (results/test_contrasts.csv)
adj = D.p_holm
excl = (lo > 0) | (hi < 0)
print("exclude zero:", excl.sum(), "| Holm-adjusted bootstrap p < 0.05:", (adj < 0.05).sum())

FW, FH = 174.0, 122.0
fig = plt.figure(figsize=(W2, FH * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
# plot region in mm
px0, px1 = 98.0, 170.0
xmin, xmax = -0.27, 0.19
X = lambda v: px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)
row_h, gap = 3.55, 1.9
y_top = FH - 9.0
ys, y = [], y_top
for g in range(6):
    for r in range(4):
        ys.append(y); y -= row_h
    y -= gap
ys = np.array(ys); y_bot = ys[-1] - row_h / 2 - 0.8

# headers
for x, t, ha in [(0.5, "Task", "left"), (24.0, "Contrast", "left"), (91.0, "ΔAUC [95% CI]", "right")]:
    ax.text(x, FH - 3.2, t, fontsize=7, color=INK2, ha=ha, va="center")
ax.plot([0.5, FW - 0.5], [FH - 5.6, FH - 5.6], color=MUTED, lw=0.6)
# equivalence band and zero line
ax.add_patch(plt.Rectangle((X(-0.02), y_bot), X(0.02) - X(-0.02), FH - 5.6 - y_bot, fc="#efede6", ec="none", zorder=0))
ax.plot([X(0), X(0)], [y_bot, FH - 5.6], color=INK2, lw=0.7, zorder=1)
for v in (-0.2, -0.1, 0.1):
    ax.plot([X(v), X(v)], [y_bot, FH - 5.6], color=GRID, lw=0.5, zorder=0)
# axis
ax.plot([px0, px1], [y_bot, y_bot], color="#b9b8b2", lw=0.6)
for v in (-0.2, -0.1, 0.0, 0.1):
    ax.plot([X(v)] * 2, [y_bot, y_bot - 0.9], color="#b9b8b2", lw=0.6)
    ax.text(X(v), y_bot - 1.6, (f"{v:+.1f}" if v else "0").replace("-", "−"), ha="center", va="top", fontsize=7, color=INK2)
ax.text((px0 + px1) / 2, y_bot - 5.6, "Paired difference in macro-AUC", ha="center", va="top", fontsize=7.5)
ax.text(X(0) - 1.0, y_bot - 9.6, "◀ favours PCA-amplitude", ha="right", va="top", fontsize=6.6, color=INK2)
ax.text(X(0) + 1.0, y_bot - 9.6, "favours native encoding ▶", ha="left", va="top", fontsize=6.6, color=INK2)
ax.text(X(0), FH - 3.2, "shaded: equivalence margin ±0.02", fontsize=6.6, color=INK2, va="center", ha="center")

col = FAM["native"]
names = {"QPIE": "QPIE-style", "FRQI": "FRQI", "PCA16": "PCA16-amp", "PCA32": "PCA32-amp"}
for i, (task, A, Bc, de, l, h) in enumerate(B):
    yy = ys[i]
    if i % 4 == 0:
        k = i // 4
        ax.text(0.5, yy, D.DS_FULL[k], fontsize=7, fontweight="bold", va="center")
        if k < 5:
            ax.plot([0.5, FW - 0.5], [ys[i + 3] - row_h / 2 - gap / 2] * 2, color=GRID, lw=0.5)
    ax.text(24.0, yy, f"{names[A]} − {names[Bc]}", fontsize=7, va="center")
    mark = "†" if adj[i] < 0.05 else ""
    ax.text(91.0, yy, f"{de:+.3f} [{l:+.3f}, {h:+.3f}]".replace("-", "−"), fontsize=7, va="center", ha="right",
            color=INK if excl[i] else INK2)
    if mark:
        ax.text(91.6, yy + 0.25, mark, fontsize=6.5, va="center", ha="left", color=INK)
    ax.plot([X(l), X(h)], [yy, yy], color=col if excl[i] else MUTED, lw=1.2, zorder=3, solid_capstyle="butt")
    mk = "^" if A == "QPIE" else "v"
    ax.scatter(X(de), yy, marker=mk, s=20, zorder=4, linewidth=0.9,
               color=col if excl[i] else "white", edgecolor=col if excl[i] else MUTED)
# key
ky = 2.2
ax.scatter([1.8], [ky], marker="^", s=18, color=col, edgecolor=col); ax.text(3.6, ky, "QPIE-style", fontsize=6.6, va="center")
ax.scatter([20.0], [ky], marker="v", s=18, color=col, edgecolor=col); ax.text(21.8, ky, "FRQI", fontsize=6.6, va="center")
ax.text(31.0, ky, "Filled: nominal 95% interval excludes 0.   Open: inconclusive.   † Holm-adjusted bootstrap p < 0.05 (post hoc).",
        fontsize=6.6, va="center", color=INK2)
save(fig, "Fig6_contrasts")
