"""Numbers plotted in the paper figures, read from ``results/`` (built by
``analysis/collect_results.py`` from the frozen artifacts). Nothing is typed in by hand.

Row order: Pneumonia, OCT, Blood, Tissue, Path, OrganA.
Column order (quantum arms): PCA16-amp, PCA32-amp, PCA8-angle, QPIE-style, FRQI.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[2] / "results"

_DS = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
_Q = ["pca16_amp", "pca32_amp", "pca8_angle", "qpie", "frqi"]
_C = ["raw784_logreg", "pca32_logreg", "raw784_rbf_svm"]

DS = ["Pneumonia", "OCT", "Blood", "Tissue", "Path", "OrganA"]
DS_FULL = ["PneumoniaMNIST", "OCTMNIST", "BloodMNIST", "TissueMNIST", "PathMNIST", "OrganAMNIST"]
N_CLASSES = [2, 4, 8, 8, 9, 11]
M = ["PCA16-amp", "PCA32-amp", "PCA8-angle", "QPIE-style", "FRQI"]
ALL_MODELS = M + ["Raw-pixel LR", "PCA32 LR", "RBF-SVM"]

_cons = pd.read_csv(RES / "test_consensus.csv")
_dev = pd.read_csv(RES / "dev_summary.csv")


def _piv(df, col, methods):
    return df.pivot(index="dataset", columns="method", values=col).loc[_DS, methods].to_numpy()


test = _piv(_cons, "macro_auc", _Q)
lr_raw_test, lr_pca_test, svm_test = _piv(_cons, "macro_auc", _C).T
AUC_ALL = np.c_[test, lr_raw_test, lr_pca_test, svm_test]
ACC = _piv(_cons, "accuracy", _Q + _C)
BACC = _piv(_cons, "balanced_accuracy", _Q + _C)
MF1 = _piv(_cons, "macro_f1", _Q + _C)

dev_mean = _piv(_dev, "val_auc_mean", _Q)
dev_sd = _piv(_dev, "val_auc_sd", _Q)
svm_dev = _piv(_dev, "val_auc_mean", ["raw784_rbf_svm"])[:, 0]
svm_dev_sd = _piv(_dev, "val_auc_sd", ["raw784_rbf_svm"])[:, 0]

_con = pd.read_csv(RES / "test_contrasts.csv")
_short = {"qpie": "QPIE", "frqi": "FRQI", "pca16_amp": "PCA16", "pca32_amp": "PCA32"}
_dsn = dict(zip(_DS, DS))
boot = [(_dsn[r.dataset], _short[r.method_a], _short[r.method_b], r.delta, r.ci95_low, r.ci95_high)
        for r in _con.itertuples()]
p_holm = _con.p_holm_bootstrap.to_numpy()

_res = pd.read_csv(RES / "resources.csv").set_index("method").loc[_Q]
qubits = _res.n_qubits.to_numpy()
layers = _res.layers.to_numpy()
qparams = _res.circuit_params.to_numpy()
prep_cnot = _res.prep_cnot.to_numpy()
ans_cnot = _res.ansatz_cnot.to_numpy()
