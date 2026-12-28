#!/usr/bin/env python
"""Write the LaTeX tables of the Supplementary Information from results/ (no hand-typed numbers).

    python analysis/make_si_tables.py      -> supplementary/tables/*.tex
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "supplementary" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DS = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
DSN = ["Pneumonia", "OCT", "Blood", "Tissue", "Path", "OrganA"]
Q = ["pca16_amp", "pca32_amp", "pca8_angle", "qpie", "frqi"]
C = ["raw784_logreg", "pca32_logreg", "raw784_rbf_svm"]
SHORT = {"qpie": "QPIE", "frqi": "FRQI", "pca16_amp": "PCA16", "pca32_amp": "PCA32"}


def f3(v, lead=True):
    s = f"{v:.3f}"
    return s if lead else s.replace("0.", ".", 1)


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


# ---- development AUC (mean ± SD), all eight models
dv = pd.read_csv(RES / "dev_summary.csv")
mean = dv.pivot(index="dataset", columns="method", values="val_auc_mean").loc[DS]
sd = dv.pivot(index="dataset", columns="method", values="val_auc_sd").loc[DS]
rows = []
for d, n in zip(DS, DSN):
    best = mean.loc[d, Q].max()
    cells = []
    for m in Q + C:
        v = f"{f3(mean.loc[d, m], False)}"
        if m in Q and np.isclose(mean.loc[d, m], best):
            v = rf"\mathbf{{{v}}}"
        cells.append(rf"${v}\pm{f3(sd.loc[d, m], False)}$")
    rows.append(f"{n} & " + " & ".join(cells) + r" \\")
write("dev_auc", "\n".join(rows))

# ---- locked-test consensus AUC, all eight models
cons = pd.read_csv(RES / "test_consensus.csv")
auc = cons.pivot(index="dataset", columns="method", values="macro_auc").loc[DS]
rows = []
for d, n in zip(DS, DSN):
    best = auc.loc[d, Q].max()
    cells = [(rf"$\mathbf{{{f3(auc.loc[d, m])}}}$" if m in Q and np.isclose(auc.loc[d, m], best)
              else f3(auc.loc[d, m])) for m in Q + C]
    rows.append(f"{n} & " + " & ".join(cells) + r" \\")
write("test_auc", "\n".join(rows))

# ---- aggregation
rk = pd.read_csv(RES / "quantum_ranks.csv").set_index("method")
lab = {"pca16_amp": "PCA16-amplitude", "pca32_amp": "PCA32-amplitude", "pca8_angle": "PCA8-angle",
       "qpie": r"\QP{}", "frqi": "FRQI", "raw784_logreg": "Raw-pixel LR", "pca32_logreg": "PCA32 LR",
       "raw784_rbf_svm": "RBF-SVM"}
rows = []
for m in Q:
    rows.append(f"{lab[m]} & {f3(auc[m].mean())} & {f3(auc[m].min())} & {rk.loc[m, 'mean_rank']:.2f} & "
                f"{rk.loc[m, 'loto_min']:.2f}--{rk.loc[m, 'loto_max']:.2f}" + r" \\")
rows.append(r"\midrule")
for m in C:
    rows.append(f"{lab[m]} & {f3(auc[m].mean())} & {f3(auc[m].min())} & -- & --" + r" \\")
write("aggregate", "\n".join(rows))

# ---- accuracy / macro-F1
acc = cons.pivot(index="dataset", columns="method", values="accuracy").loc[DS]
f1 = cons.pivot(index="dataset", columns="method", values="macro_f1").loc[DS]
rows = [f"{n} & " + " & ".join(f"{f3(acc.loc[d, m], False)}/{f3(f1.loc[d, m], False)}" for m in Q + C) + r" \\"
        for d, n in zip(DS, DSN)]
write("acc_f1", "\n".join(rows))

# ---- contrasts
con = pd.read_csv(RES / "test_contrasts.csv")
sg = lambda v: (f"{v:+.3f}").replace("-", "-")


def pfmt(p):
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


rows = []
for i, r in enumerate(con.itertuples()):
    first = DSN[DS.index(r.dataset)] if i % 4 == 0 else ""
    if i % 4 == 0 and i:
        rows.append(r"\addlinespace[2pt]")
    rows.append(f"{first} & {SHORT[r.method_a]} $-$ {SHORT[r.method_b]} & ${sg(r.delta)}$ & "
                f"$[{sg(r.ci95_low)},{sg(r.ci95_high)}]$ & {'yes' if r.excludes_zero else 'no'} & "
                f"{pfmt(r.p_bootstrap)} & {pfmt(r.p_holm_bootstrap)} & {pfmt(r.p_holm_normal_approx)}" + r" \\")
write("contrasts", "\n".join(rows))

# ---- readout diagnostics
ro = pd.read_csv(RES / "readout_recovered_summary.csv")
sh = pd.read_csv(RES / "test_prediction_distribution.csv")
rows = []
for d in ["bloodmnist", "tissuemnist", "pathmnist", "organamnist"]:
    s = ro[ro.dataset == d].set_index("method")
    h = sh[sh.dataset == d].set_index("method")
    rows.append(f"{DSN[DS.index(d)]} & " + " & ".join(
        f"{s.loc[m, 'readout_sd_mean']:.3f} / {s.loc[m, 'class_eta2']:.2f} / {100 * h.loc[m, 'top_class_share']:.0f}"
        for m in Q) + r" \\")
write("readout", "\n".join(rows))

# ---- PathMNIST per-class AUC
pc = pd.read_csv(RES / "test_per_class_auc.csv")
labels = json.loads((ROOT / "data" / "medmnist_info.json").read_text())["pathmnist"]["label"]
t = pc[pc.dataset == "pathmnist"].pivot(index="class", columns="method", values="ovr_auc")
cols = Q + ["raw784_logreg", "pca32_logreg", "raw784_rbf_svm"]
rows = [f"{labels[str(c)].capitalize()} & " + " & ".join(f"{t.loc[c, m]:.2f}" for m in cols) + r" \\"
        for c in t.index]
write("path_perclass", "\n".join(rows))

print("tables written to", OUT)
