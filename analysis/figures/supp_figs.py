"""Supplementary figures S2-S4 for the V3 figure set."""
import sys
import numpy as np
from scipy import stats
import paper_data as D
from style import (plt, MM, W1, INK, INK2, MUTED, GRID, ARM_COL, ARM_MK, ARM_LABEL, ARM_SHORT, save, hairline_grid)
from matplotlib.lines import Line2D

T = D.test

# ---------------- S2: leave-one-task-out average ranks ----------------
R = stats.rankdata(-T, axis=1)
loo = np.array([np.delete(R, i, axis=0).mean(0) for i in range(6)])
full = R.mean(0)
FW, FH = 126.0, 62.0
fig = plt.figure(figsize=(FW * MM, FH * MM))
ax = fig.add_axes([16 / FW, 12 / FH, 88 / FW, 46 / FH])
xs = np.arange(7)
for j in range(5):
    yv = np.r_[full[j], loo[:, j]]
    ax.plot(xs, yv, color=ARM_COL[j], lw=1.0, zorder=2)
    ax.scatter(xs, yv, marker=ARM_MK[j], s=16, color=ARM_COL[j], edgecolor="white", linewidth=0.5, zorder=3)
order = np.argsort(loo[-1])
ends = loo[-1].copy()
# spread end labels that would collide
lab_y = {}
for j in order:
    y = ends[j]
    while any(abs(y - v) < 0.22 for v in lab_y.values()):
        y += 0.22
    lab_y[j] = y
for j in range(5):
    ax.annotate(ARM_SHORT[j], (6, ends[j]), xytext=(6.35, lab_y[j]), va="center", fontsize=6.6,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4) if abs(lab_y[j] - ends[j]) > 0.05 else None)
ax.set_xticks(xs, ["All six\ntasks"] + [f"without\n{d}" for d in D.DS], fontsize=6.4)
ax.set_xlim(-0.4, 6.2); ax.set_ylim(5.2, 0.8); ax.set_yticks([1, 2, 3, 4, 5])
ax.axvline(0.5, color=GRID, lw=0.8)
ax.set_ylabel("Average rank (1 = best)")
hairline_grid(ax, "y")
ax.spines["right"].set_visible(False)
fig.subplots_adjust()
save(fig, "FigS3_rank_stability")

# ---------------- S3: PathMNIST, all models, three endpoints ----------------
p = 4
models = D.ALL_MODELS
mk = ARM_MK + ["o", "s", "D"]
col = ARM_COL + [MUTED, MUTED, INK]
metrics = [("Macro-AUC", D.AUC_ALL[p], 0.5, "chance 0.5"), ("Balanced accuracy", D.BACC[p], 1 / 9, "1/9"),
           ("Macro-F1", D.MF1[p], None, None)]
FW, FH = 126.0, 58.0
fig = plt.figure(figsize=(FW * MM, FH * MM))
for m, (name, vals, ref, rlab) in enumerate(metrics):
    ax = fig.add_axes([(30 + m * 32.5) / FW, 9 / FH, 28 / FW, 44 / FH])
    for i in range(8):
        ax.plot([0, vals[i]], [i, i], color=GRID, lw=0.6, zorder=1)
        ax.scatter(vals[i], i, marker=mk[i], s=22, color=col[i], edgecolor="white", linewidth=0.5, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.text(ref, -0.9, rlab, fontsize=6.0, color=INK2, ha="center", va="bottom")
    ax.set_ylim(7.6, -1.0)
    ax.set_xlim(0, 0.9 if m == 0 else 0.45); ax.set_xticks([0, 0.4, 0.8] if m == 0 else [0, 0.2, 0.4])
    ax.set_title(name, fontsize=7, pad=8, loc="left")
    ax.axhline(4.5, color=MUTED, lw=0.5)
    ax.set_yticks(range(8), models if m == 0 else [""] * 8)
    ax.tick_params(axis="y", length=0, labelsize=6.8)
    ax.spines["left"].set_visible(False)
    hairline_grid(ax, "x")
    i = 3
    ax.text(vals[i] + (0.02 if m == 0 else 0.012), i, f"{vals[i]:.3f}", va="center", fontsize=6.3, color=INK)
save(fig, "FigS5_path_metrics")

# ---------------- S4: development versus locked test ----------------
FW, FH = 84.0, 74.0
fig = plt.figure(figsize=(W1, FH * MM))
ax = fig.add_axes([13 / FW, 17.5 / FH, 68 / FW, 54 / FH])
ax.plot([0.45, 1.0], [0.45, 1.0], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
for j in range(5):
    ax.errorbar(D.dev_mean[:, j], T[:, j], xerr=D.dev_sd[:, j], fmt="none", ecolor=ARM_COL[j], elinewidth=0.6,
                alpha=0.7, zorder=2)
    ax.scatter(D.dev_mean[:, j], T[:, j], marker=ARM_MK[j], s=20, color=ARM_COL[j], edgecolor="white",
               linewidth=0.5, zorder=3)
rho = stats.spearmanr(D.dev_mean.ravel(), T.ravel()).statistic
ax.annotate("PathMNIST, QPIE-style", (D.dev_mean[4, 3], T[4, 3]), xytext=(0.60, 0.49), fontsize=6.3, va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.text(0.47, 0.97, f"Spearman ρ = {rho:.3f} (30 task–arm pairs)", fontsize=6.4, color=INK2, va="top")
ax.set_xlim(0.45, 1.0); ax.set_ylim(0.45, 1.0); ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Development macro-AUC (mean ± SD, VAL250)"); ax.set_ylabel("Locked-test consensus macro-AUC")
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
hs = [Line2D([], [], ls="", marker=ARM_MK[j], ms=4.5, mfc=ARM_COL[j], mec="white", mew=0.4) for j in range(5)]
fig.legend(hs, ARM_SHORT, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False, fontsize=6.4,
           handletextpad=0.2, columnspacing=0.8)
print("spearman", round(rho, 4))
save(fig, "FigS4_dev_vs_test")
