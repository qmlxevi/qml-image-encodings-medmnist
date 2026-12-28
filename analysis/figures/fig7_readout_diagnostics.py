"""Fig. 7 - what reached the four readouts on the locked test images (post hoc).

a  Readout spread (mean SD of the four Z expectations across the 250 test images) against
   class structure (fraction of readout variance explained by the class means), for the four
   tasks whose readouts can be recovered exactly from the saved probabilities (C >= 5).
b  PathMNIST one-vs-rest AUC per class for the consensus models of QPIE-style, FRQI and
   PCA8-angle, with the share of test images each model assigns to its most frequent class.
Reads results/readout_recovered_summary.csv, results/test_per_class_auc.csv and
results/test_prediction_distribution.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import plt, MM, W2, INK, INK2, MUTED, GRID, ARM_COL, ARM_MK, ARM_LABEL, save, panel_label

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
Q = ["pca16_amp", "pca32_amp", "pca8_angle", "qpie", "frqi"]
TASKS = {"bloodmnist": "Blood", "tissuemnist": "Tissue", "pathmnist": "Path", "organamnist": "OrganA"}

ro = pd.read_csv(RES / "readout_recovered_summary.csv")
pc = pd.read_csv(RES / "test_per_class_auc.csv")
share = pd.read_csv(RES / "test_prediction_distribution.csv")
labels = json.loads((ROOT / "data" / "medmnist_info.json").read_text())["pathmnist"]["label"]
short = {"adipose": "Adipose", "background": "Background", "debris": "Debris", "lymphocytes": "Lymphocytes",
         "mucus": "Mucus", "smooth muscle": "Smooth muscle", "normal colon mucosa": "Normal mucosa",
         "cancer-associated stroma": "Tumour stroma",
         "colorectal adenocarcinoma epithelium": "Tumour epithelium"}

fig = plt.figure(figsize=(W2, 78 * MM))
axA = fig.add_axes([0.065, 0.16, 0.36, 0.68])
axB = fig.add_axes([0.62, 0.16, 0.36, 0.68])

# ---------------- panel a ----------------
for (ds, tname) in TASKS.items():
    sub = ro[ro.dataset == ds].set_index("method").loc[Q]
    for i, m in enumerate(Q):
        x, y = sub.loc[m, "readout_sd_mean"], sub.loc[m, "class_eta2"]
        hot = ds == "pathmnist"
        axA.scatter(x, y, marker=ARM_MK[i], s=30 if hot else 18, color=ARM_COL[i] if hot else "white",
                    edgecolor=ARM_COL[i], linewidth=0.9, zorder=4 if hot else 3)
q = ro[(ro.dataset == "pathmnist")].set_index("method")
axA.annotate("QPIE-style on Path:\nreadouts nearly constant\nand unrelated to class",
             xy=(q.loc["qpie", "readout_sd_mean"], q.loc["qpie", "class_eta2"]), xytext=(0.0135, 0.30),
             fontsize=6.6, color=INK, ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=4))
axA.annotate("FRQI on Path:\nsmall but class-structured",
             xy=(q.loc["frqi", "readout_sd_mean"], q.loc["frqi", "class_eta2"]), xytext=(0.033, 0.86),
             fontsize=6.6, color=INK, ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=4))
axA.set_xscale("log")
axA.set_xlim(0.008, 0.6)
axA.set_ylim(0, 0.92)
axA.set_xticks([0.01, 0.03, 0.1, 0.3])
axA.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
axA.grid(True, color=GRID, lw=0.5)
axA.set_axisbelow(True)
axA.set_xlabel("Readout spread across test images (mean SD of e$_0$…e$_3$)")
axA.set_ylabel("Class structure of readouts (η²)")
h = [Line2D([], [], marker=ARM_MK[i], ls="", color=ARM_COL[i], mec=ARM_COL[i], ms=4.2, label=ARM_LABEL[i])
     for i in range(5)]
h += [Line2D([], [], marker="o", ls="", color="white", mec=MUTED, ms=4.2, label="open: Blood, Tissue, OrganA (a)"),
      Line2D([], [], marker="o", ls="", color=MUTED, mec=MUTED, ms=5, label="filled: Path")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=7, frameon=False, fontsize=6.4,
           handletextpad=0.15, columnspacing=1.0)
panel_label(fig, 0.005, 0.90, "a", transform=fig.transFigure)

# ---------------- panel b ----------------
show = [("qpie", 3), ("frqi", 4), ("pca8_angle", 2)]
cls = list(range(9))
yy = np.arange(9)[::-1]
axB.axvline(0.5, color=INK2, lw=0.7, zorder=1)
for c in cls:
    axB.axhline(yy[c], color=GRID, lw=0.5, zorder=0)
offs = {"qpie": 0.22, "frqi": 0.0, "pca8_angle": -0.22}
for m, i in show:
    v = pc[(pc.dataset == "pathmnist") & (pc.method == m)].set_index("class").loc[cls, "ovr_auc"].to_numpy()
    axB.scatter(v, yy + offs[m], marker=ARM_MK[i], s=20, color=ARM_COL[i], edgecolor=ARM_COL[i], zorder=3,
                linewidth=0.8)
axB.set_yticks(yy)
axB.set_yticklabels([short[labels[str(c)]] for c in cls])
axB.set_xlim(0.3, 1.02)
axB.set_ylim(-0.7, 8.7)
axB.set_xlabel("PathMNIST one-vs-rest AUC (locked test, consensus)")
axB.tick_params(axis="y", length=0)
axB.spines["left"].set_visible(False)
sh = share[share.dataset == "pathmnist"].set_index("method")
txt = "\n".join(f"{ARM_LABEL[i]}: {sh.loc[m, 'top_class_share']*100:.0f}% of images → one class"
                for m, i in show)
axB.text(0.507, -0.55, "chance", fontsize=6.4, color=INK2, ha="left", va="bottom")
print(txt)
panel_label(fig, 0.47, 0.90, "b", transform=fig.transFigure)

save(fig, "Fig7_readout_diagnostics")
print(ro[ro.dataset == "pathmnist"].round(3).to_string(index=False))
