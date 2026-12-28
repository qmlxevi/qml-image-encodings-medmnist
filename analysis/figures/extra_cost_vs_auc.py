"""Extra figure (not in the article; the article reports these costs in Table 2): logical loading cost
versus discrimination (single column). Each arm sits at its total
reference CNOT count; small markers are the six tasks, the large marker is the across-task mean."""
import sys
import numpy as np
import paper_data as D
from style import plt, MM, W1, INK, INK2, MUTED, GRID, ARM_COL, ARM_MK, ARM_SHORT, LR_COL, SVM_COL, save

T = D.test
tot = D.prep_cnot + D.ans_cnot
xpos = tot.astype(float).copy()
xpos[3] *= 0.80; xpos[4] *= 1.25           # dodge QPIE (1042) and FRQI (1046) apart on the log axis
FW, FH = 84.0, 80.0
fig = plt.figure(figsize=(W1, FH * MM))
ax = fig.add_axes([13.0 / FW, 23.5 / FH, 69.0 / FW, 54.0 / FH])
for j in range(5):
    ax.scatter(np.full(6, xpos[j]), T[:, j], marker=ARM_MK[j], s=9, facecolor="white", edgecolor=ARM_COL[j],
               linewidth=0.7, zorder=3)
    ax.scatter(xpos[j], T[:, j].mean(), marker=ARM_MK[j], s=42, color=ARM_COL[j], edgecolor="white",
               linewidth=0.7, zorder=4)
lr = (D.lr_raw_test.mean() + D.lr_pca_test.mean()) / 2
ax.axhline(D.svm_test.mean(), color=SVM_COL, lw=0.9, zorder=2)
ax.axhline(lr, color=LR_COL, lw=0.9, zorder=2)
ax.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.text(80, D.svm_test.mean() + 0.008, f"RBF-SVM mean {D.svm_test.mean():.3f}", fontsize=6.3, color=INK, va="bottom")
ax.text(80, lr + 0.008, "logistic regression, mean 0.80", fontsize=6.3, color=INK2, va="bottom")
ax.text(80, 0.506, "chance", fontsize=6.3, color=INK2, va="bottom")
from matplotlib.lines import Line2D
hs = [Line2D([], [], ls="", marker=ARM_MK[j], ms=5, mfc=ARM_COL[j], mec="white", mew=0.5) for j in range(5)]
leg = fig.legend(hs, [f"{ARM_SHORT[j]}: {D.qubits[j]} qubits, {tot[j]} CNOTs" for j in range(5)],
                loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=6.2, handletextpad=0.3,
                labelspacing=0.35, ncol=2, columnspacing=0.8,
                title="Large marker: mean over the six tasks; small markers: individual tasks", title_fontsize=6.2)
leg._legend_box.align = "left"
leg.get_title().set_color(INK2)
ax.set_xscale("log"); ax.set_xlim(12, 3000); ax.set_ylim(0.40, 1.0)
ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1000", "2000"])
ax.minorticks_off()
ax.set_xlabel("Reference logical CNOTs, preparation + ansatz (log scale)")
ax.set_ylabel("Locked-test macro-AUC")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
save(fig, "Extra_cost_vs_auc")
