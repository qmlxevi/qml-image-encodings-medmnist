"""Fig. 5 - (a) locked-test macro-AUC per task: five quantum arms dodged within each task, with the
logistic-regression and RBF-SVM controls as reference ticks; (b) average rank across tasks with the
leave-one-task-out range."""
import sys
import numpy as np
from scipy import stats
import paper_data as D
from style import (plt, MM, W2, INK, INK2, MUTED, GRID, ARM_COL, ARM_MK, ARM_LABEL, SVM_COL, LR_COL,
                   save, hairline_grid)
from matplotlib.lines import Line2D

T = D.test
FW, FH = 174.0, 96.0
fig = plt.figure(figsize=(W2, FH * MM))
def ax_mm(x, y, w, h): return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

# ---- shared legend (top) ----
handles = [Line2D([], [], ls="", marker=ARM_MK[j], ms=5, mfc=ARM_COL[j], mec="white", mew=0.5) for j in range(5)]
handles += [Line2D([], [], color=LR_COL, lw=1.1), Line2D([], [], color=SVM_COL, lw=1.6)]
labels = ARM_LABEL + ["Logistic regression (raw, PCA32)", "RBF-SVM"]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=7, frameon=False,
           handlelength=1.4, handletextpad=0.4, columnspacing=1.1, fontsize=6.7)

# ---- a: dot plot ----
ax = ax_mm(24.0, 9.0, 94.0, 75.0)
fig.text(0.5 / FW, 89.5 / FH, "a", fontsize=9, fontweight="bold", va="top")
fig.text(4.2 / FW, 89.5 / FH, "Locked-test macro-AUC by task", fontsize=7.5, fontweight="bold", va="top")
lane, gap = 1.0, 1.6
ycent = []
y = 0.0
for i in range(6):
    ys = y + np.arange(5) * lane
    ycent.append(ys.mean())
    if i % 2 == 0:
        ax.axhspan(ys[0] - 0.75, ys[-1] + 0.75, color="#f6f5f1", zorder=0, lw=0)
    for ref, col, lw in [(D.lr_raw_test[i], LR_COL, 1.1), (D.lr_pca_test[i], LR_COL, 1.1), (D.svm_test[i], SVM_COL, 1.6)]:
        ax.plot([ref, ref], [ys[0] - 0.55, ys[-1] + 0.55], color=col, lw=lw, zorder=2, solid_capstyle="butt")
    for j in range(5):
        ax.scatter(T[i, j], ys[j], marker=ARM_MK[j], s=26, color=ARM_COL[j], edgecolor="white", linewidth=0.6, zorder=4)
    y = ys[-1] + lane + gap
ax.set_ylim(y - gap - lane + 0.9, -0.9)
ax.set_yticks([])
for i, yc in enumerate(ycent):
    ax.text(-0.012, yc - 0.35, D.DS_FULL[i], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
    ax.text(-0.012, yc + 0.85, f"{D.N_CLASSES[i]} classes", transform=ax.get_yaxis_transform(), ha="right",
            va="center", fontsize=6.4, color=INK2)
ax.spines["left"].set_visible(False)
ax.set_xlim(0.45, 1.0); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.text(0.503, -0.75, "chance", fontsize=6.3, color=INK2, va="bottom")
ax.set_xlabel("Consensus macro-AUC on TEST250")
hairline_grid(ax, "x")
# selective direct labels: the pathology failure and its FRQI counterpart
yP = ycent[4] - 2 * lane
ax.annotate("QPIE-style 0.477", (T[4, 3], yP + 3 * lane), xytext=(0.52, yP + 3 * lane - 0.05), va="center",
            fontsize=6.4, color=INK, arrowprops=None)

# ---- b: average rank with leave-one-task-out range ----
R = stats.rankdata(-T, axis=1)
avg = R.mean(0)
loo = np.array([np.delete(R, i, axis=0).mean(0) for i in range(6)])
fr = stats.friedmanchisquare(*T.T)
order = np.argsort(avg)
fig.text(121.0 / FW, 89.5 / FH, "b", fontsize=9, fontweight="bold", va="top")
fig.text(124.7 / FW, 89.5 / FH, "Average rank of the quantum arms", fontsize=7.5, fontweight="bold", va="top")
bx = ax_mm(146.0, 42.0, 26.0, 42.0)
for r, j in enumerate(order):
    bx.plot([loo[:, j].min(), loo[:, j].max()], [r, r], color=MUTED, lw=1.0, zorder=2)
    bx.scatter(avg[j], r, marker=ARM_MK[j], s=30, color=ARM_COL[j], edgecolor="white", linewidth=0.6, zorder=4)
    bx.text(5.35, r, f"{avg[j]:.2f}", va="center", ha="right", fontsize=6.7, color=INK)
bx.set_yticks(range(5), [ARM_LABEL[j] for j in order]); bx.tick_params(axis="y", length=0, pad=3, labelsize=7)
bx.spines["left"].set_visible(False)
bx.set_ylim(4.6, -0.6); bx.set_xlim(0.8, 5.4); bx.set_xticks([1, 2, 3, 4, 5])
bx.set_xlabel("Average rank (1 = best)")
hairline_grid(bx, "x")
fig.text(124.7 / FW, 30.0 / FH,
         f"Line: range when any one task is left out.\n"
         f"Friedman χ² = {fr.statistic:.2f}, 4 df, p = {fr.pvalue:.3f};\n"
         f"Kendall W = {fr.statistic / 24:.2f}. No ordering is established.",
         fontsize=6.5, color=INK2, va="top", linespacing=1.35)
print("avg ranks", dict(zip(D.M, avg.round(2))), "loo PCA8", loo[:, 2].min().round(2), loo[:, 2].max().round(2),
      "friedman", round(fr.statistic, 3), round(fr.pvalue, 4))
save(fig, "Fig5_discrimination")
