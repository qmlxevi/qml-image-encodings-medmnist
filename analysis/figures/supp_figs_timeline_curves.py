"""Supplementary figures S1 (timeline) and S6 (training curves).

FigS1_timeline        study timeline recorded from the original export (provenance/timeline.csv)
FigS6_training_curves validation macro-AUC per epoch for every task and arm (results/training_curves.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import plt, MM, W2, INK, INK2, MUTED, GRID, ARM_COL, ARM_LABEL, save

ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ timeline
tl = pd.read_csv(ROOT / "provenance" / "timeline.csv", parse_dates=["first_local", "last_local"])
t0 = pd.Timestamp("2026-09-24 08:00")
hrs = lambda t: (t - t0).total_seconds() / 3600
lanes = [
    ("Manifests (TEST250 sealed)", lambda r: r.stage.startswith("1"), MUTED),
    ("Pneumonia pilot, no epoch minimum", lambda r: r.stage.startswith("2"), "#b9b8b2"),
    ("Quantum development, frozen rule", lambda r: r.stage.startswith("3"), ARM_COL[0]),
    ("Protocol freeze (SHA-256)", lambda r: r.stage.startswith("4"), INK),
    ("Classical development", lambda r: r.stage.startswith("5"), ARM_COL[2]),
    ("Locked test, scored once", lambda r: r.stage.startswith(("7", "8")), ARM_COL[3]),
]
fig, ax = plt.subplots(figsize=(W2, 58 * MM))
for i, (name, sel, col) in enumerate(lanes):
    y = len(lanes) - 1 - i
    for r in tl[tl.apply(sel, axis=1)].itertuples():
        a, b = hrs(r.first_local), hrs(r.last_local)
        w = max(b - a, 0.35)
        ax.barh(y, w, left=a, height=0.5, color=col, edgecolor="none")
        if r.stage.startswith("3"):
            lab = {"pneumoniamnist": "Pn", "octmnist": "OCT", "bloodmnist": "Bl", "tissuemnist": "Ti",
                   "pathmnist": "Pa", "organamnist": "Or"}[r.item]
            ax.text(a + w / 2, y + 0.38, lab, ha="center", va="bottom", fontsize=5.8, color=INK2)
    ax.text(-0.6, y, name, ha="right", va="center", fontsize=6.8)
fz = hrs(tl[tl.stage.str.startswith("4")].first_local.iloc[0])
ax.axvline(fz, color=INK, lw=0.6, ls=(0, (2, 2)))
ax.text(fz + 0.4, len(lanes) - 0.45, "freeze 25 Sep 12:44 CEST", fontsize=6.3, va="center", color=INK)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ticks = [0, 16, 24, 40, 48, 64]
ax.set_xticks([t + 0 for t in [4, 16, 28, 40, 52, 64]])
ax.set_xticklabels(["24 Sep 12:00", "25 Sep 00:00", "25 Sep 12:00", "26 Sep 00:00", "26 Sep 12:00",
                    "27 Sep 00:00"])
ax.set_xlim(0, 66)
ax.set_ylim(-0.6, len(lanes) - 0.2)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
fig.subplots_adjust(left=0.27, right=0.99, top=0.97, bottom=0.14)
save(fig, "FigS1_timeline")

# ------------------------------------------------------------ training curves
cur = pd.read_csv(ROOT / "results" / "training_curves.csv")
DS = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
NAME = ["PneumoniaMNIST", "OCTMNIST", "BloodMNIST", "TissueMNIST", "PathMNIST", "OrganAMNIST"]
Q = ["pca16_amp", "pca32_amp", "pca8_angle", "qpie", "frqi"]
STY = ["-", "--", "-", "-", "--"]
fig, axs = plt.subplots(2, 3, figsize=(W2, 92 * MM), sharex=True)
for ax, ds, nm in zip(axs.ravel(), DS, NAME):
    for i, m in enumerate(Q):
        sub = cur[(cur.dataset == ds) & (cur.method == m)]
        g = sub.groupby("epoch").val_macro_auc
        med, n = g.median(), g.size()
        med = med[n >= 3]  # median shown while at least three of five runs are still training
        ax.plot(med.index, med.values, color=ARM_COL[i], lw=1.0, ls=STY[i])
    ax.axvline(50, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.set_title(nm, fontsize=7.5, loc="left")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
for ax in axs[1]:
    ax.set_xlabel("Epoch")
fig.supylabel("Validation macro-AUC (median of five repetitions)", fontsize=7.5, x=0.012)
h = [Line2D([], [], color=ARM_COL[i], ls=STY[i], lw=1.2, label=ARM_LABEL[i]) for i in range(5)]
h.append(Line2D([], [], color=MUTED, ls=(0, (2, 2)), lw=0.8, label="earliest permitted stop (epoch 50)"))
fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, 1.0),
           handlelength=2.2, columnspacing=1.0)
fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.11, hspace=0.35, wspace=0.22)
save(fig, "FigS6_training_curves")
print("saved FigS1_timeline and FigS6_training_curves")
