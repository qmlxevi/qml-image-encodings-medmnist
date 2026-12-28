"""Every number printed in the manuscript must equal the value rebuilt from the frozen artifacts.

The values below were transcribed from the submitted manuscript (version V8) and the Supplementary
Information, independently of the analysis code. Each is compared with results/ (or the artifacts)
to the precision printed in the paper: a value printed with k decimals must be within half a unit of
the k-th decimal. If the manuscript is revised, update this file together with it; a failing test
then points at a transcription or rounding error in the text, not in the analysis.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import _common as C  # noqa: E402

DS = C.DATASETS
Q = C.QUANTUM
ALL = C.QUANTUM + C.CLASSICAL


def close(value, printed: str):
    """value agrees with the printed string to its printed precision."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return abs(float(value) - float(printed)) <= 0.5 * 10 ** (-decimals) + 1e-12


def check(value, printed, what):
    assert close(value, printed), f"{what}: paper prints {printed}, artifacts give {value:.6f}"


@pytest.fixture(scope="module")
def auc():
    c = pd.read_csv(RES / "test_consensus.csv")
    return c.pivot(index="dataset", columns="method", values="macro_auc")


# Table 3: rows Pneumonia..OrganA; columns PCA16 PCA32 PCA8 QPIE FRQI | LR raw, LR PCA32, RBF-SVM
TABLE3 = """
0.864 0.878 0.932 0.931 0.924 0.939 0.925 0.958
0.646 0.653 0.616 0.660 0.642 0.614 0.604 0.804
0.854 0.866 0.891 0.850 0.863 0.923 0.926 0.936
0.570 0.628 0.664 0.689 0.658 0.681 0.695 0.727
0.677 0.685 0.762 0.477 0.747 0.731 0.725 0.806
0.848 0.852 0.900 0.810 0.859 0.930 0.919 0.953
"""
TABLE3_MEAN = "0.743 0.760 0.794 0.736 0.782 0.803 0.799 0.864".split()
TABLE3_RANK = "4.17 3.00 1.83 3.17 2.83".split()


def test_table3_locked_test_auc(auc):
    for ds, row in zip(DS, TABLE3.split("\n")[1:-1]):
        for m, printed in zip(ALL, row.split()):
            check(auc.loc[ds, m], printed, f"Table 3 {ds}/{m}")
    for m, printed in zip(ALL, TABLE3_MEAN):
        check(auc.loc[DS, m].mean(), printed, f"Table 3 mean {m}")
    ranks = auc.loc[DS, Q].rank(axis=1, ascending=False).mean()
    for m, printed in zip(Q, TABLE3_RANK):
        check(ranks[m], printed, f"Table 3 mean rank {m}")


def test_section_4_1_text(auc):
    qa = auc.loc[DS, Q]
    for ds, printed in zip(DS, "0.068 0.045 0.041 0.119 0.285 0.089".split()):   # within-task ranges
        check(qa.loc[ds].max() - qa.loc[ds].min(), printed, f"range {ds}")
    for ds, printed in zip(DS, "0.026 0.144 0.046 0.038 0.044 0.054".split()):   # SVM minus best quantum
        check(auc.loc[ds, "raw784_rbf_svm"] - qa.loc[ds].max(), printed, f"SVM gap {ds}")
    s = json.loads((RES / "summary_statistics.json").read_text())
    check(s["spearman_dev_vs_test_quantum"], "0.936", "Spearman dev vs test")
    check(s["friedman_chi2"], "6.67", "Friedman statistic")
    check(s["p"], "0.155", "Friedman p")
    check(s["kendall_W"], "0.278", "Kendall W")
    assert s["df"] == 4
    rk = pd.read_csv(RES / "quantum_ranks.csv").set_index("method")
    check(rk.loc["pca8_angle", "loto_min"], "1.20", "LOTO min PCA8")
    check(rk.loc["pca8_angle", "loto_max"], "2.00", "LOTO max PCA8")
    assert (rk.loc["pca8_angle", "loto_max"] <= rk.drop("pca8_angle").loto_min).all()  # best rank under every LOTO


# Fig. 6 / Table S7: delta, lower, upper, Holm-adjusted bootstrap p < 0.05 (dagger)
CONTRASTS = """
pneumoniamnist qpie pca16_amp +0.067 +0.025 +0.111 1
pneumoniamnist frqi pca16_amp +0.060 +0.020 +0.097 1
pneumoniamnist qpie pca32_amp +0.053 +0.017 +0.092 0
pneumoniamnist frqi pca32_amp +0.046 +0.010 +0.084 0
octmnist qpie pca16_amp +0.014 -0.030 +0.058 0
octmnist frqi pca16_amp -0.004 -0.046 +0.036 0
octmnist qpie pca32_amp +0.007 -0.031 +0.049 0
octmnist frqi pca32_amp -0.011 -0.052 +0.029 0
bloodmnist qpie pca16_amp -0.004 -0.028 +0.020 0
bloodmnist frqi pca16_amp +0.009 -0.017 +0.035 0
bloodmnist qpie pca32_amp -0.016 -0.038 +0.007 0
bloodmnist frqi pca32_amp -0.003 -0.025 +0.019 0
tissuemnist qpie pca16_amp +0.119 +0.072 +0.165 1
tissuemnist frqi pca16_amp +0.088 +0.043 +0.132 1
tissuemnist qpie pca32_amp +0.061 +0.012 +0.106 0
tissuemnist frqi pca32_amp +0.030 -0.008 +0.069 0
pathmnist qpie pca16_amp -0.200 -0.246 -0.154 1
pathmnist frqi pca16_amp +0.070 +0.035 +0.106 1
pathmnist qpie pca32_amp -0.207 -0.254 -0.163 1
pathmnist frqi pca32_amp +0.062 +0.030 +0.094 1
organamnist qpie pca16_amp -0.038 -0.068 -0.004 0
organamnist frqi pca16_amp +0.011 -0.012 +0.035 0
organamnist qpie pca32_amp -0.042 -0.073 -0.008 0
organamnist frqi pca32_amp +0.007 -0.015 +0.030 0
"""


def test_figure6_contrasts():
    ct = pd.read_csv(RES / "test_contrasts.csv").set_index(["dataset", "method_a", "method_b"])
    rows = [r.split() for r in CONTRASTS.strip().split("\n")]
    assert len(rows) == 24 == len(ct)
    for ds, a, b, d, lo, hi, dagger in rows:
        r = ct.loc[(ds, a, b)]
        check(r.delta, d, f"delta {ds} {a}-{b}")
        check(r.ci95_low, lo, f"lower {ds} {a}-{b}")
        check(r.ci95_high, hi, f"upper {ds} {a}-{b}")
        assert (r.p_holm_bootstrap < 0.05) == bool(int(dagger)), f"Holm dagger {ds} {a}-{b}"
    assert ct.excludes_zero.sum() == 13                       # "Thirteen of 24 nominal intervals"
    assert (ct.ci95_low > 0).sum() == 9 and (ct.ci95_high < 0).sum() == 4
    assert not ct.inside_pm002.any()                          # "No interval lies wholly inside +-0.02"
    assert (ct.p_holm_normal_approx < 0.05).sum() == 8        # both Holm versions retain the same eight


def test_section_4_2_and_4_3_text():
    dv = pd.read_csv(RES / "dev_summary.csv").set_index(["dataset", "method"])
    check(dv.loc[("pathmnist", "qpie"), "val_auc_mean"], "0.532", "dev Path QPIE mean")
    check(dv.loc[("pathmnist", "qpie"), "val_auc_sd"], "0.017", "dev Path QPIE SD")
    check(dv.loc[("pathmnist", "frqi"), "val_auc_mean"], "0.707", "dev Path FRQI mean")
    check(dv.loc[("pathmnist", "frqi"), "val_auc_sd"], "0.017", "dev Path FRQI SD")
    cons = pd.read_csv(RES / "test_consensus.csv").set_index(["dataset", "method"])
    check(cons.loc[("pathmnist", "qpie"), "accuracy"], "0.104", "Path QPIE accuracy")
    check(cons.loc[("pathmnist", "qpie"), "macro_f1"], "0.034", "Path QPIE macro-F1")
    check(cons.loc[("pathmnist", "qpie"), "balanced_accuracy"], "0.107", "Path QPIE balanced accuracy (Fig. S5)")
    check(cons.loc[("pathmnist", "pca8_angle"), "accuracy"], "0.284", "Path PCA8 accuracy")
    check(cons.loc[("pathmnist", "pca8_angle"), "macro_f1"], "0.228", "Path PCA8 macro-F1")

    ro = pd.read_csv(RES / "readout_recovered_summary.csv").set_index(["dataset", "method"])
    check(ro.loc[("pathmnist", "qpie"), "readout_sd_mean"], "0.012", "Path QPIE readout spread")
    pca_spreads = ro.loc[[("pathmnist", m) for m in ("pca16_amp", "pca32_amp", "pca8_angle")], "readout_sd_mean"]
    check(pca_spreads.min(), "0.26", "Path PCA spread low")
    check(pca_spreads.max(), "0.35", "Path PCA spread high")
    check(ro.loc[("pathmnist", "qpie"), "class_eta2"], "0.04", "Path QPIE eta2")
    others = ro.loc[[("pathmnist", m) for m in Q if m != "qpie"], "class_eta2"]
    check(others.min(), "0.35", "Path eta2 low")
    check(others.max(), "0.70", "Path eta2 high")
    for ds, sp, eta in (("bloodmnist", "0.04", "0.80"), ("tissuemnist", "0.02", "0.16"),
                        ("pathmnist", None, "0.70"), ("organamnist", None, "0.67")):
        if sp:
            check(ro.loc[(ds, "frqi"), "readout_sd_mean"], sp, f"FRQI spread {ds}")
            assert ro.loc[ds].readout_sd_mean.idxmin() == "frqi"
        check(ro.loc[(ds, "frqi"), "class_eta2"], eta, f"FRQI eta2 {ds}")
        assert ro.loc[ds].class_eta2.idxmax() == "frqi"       # most class-structured on all four tasks
    assert pd.read_csv(RES / "readout_recovered_runs.csv").max_residual.max() <= 3e-13

    share = pd.read_csv(RES / "test_prediction_distribution.csv").set_index(["dataset", "method"])
    for m, printed in (("qpie", "90"), ("frqi", "35"), ("pca8_angle", "28")):     # Fig. 7 caption, percent
        check(100 * share.loc[("pathmnist", m), "top_class_share"], printed, f"top-class share {m}")
    pc = pd.read_csv(RES / "test_per_class_auc.csv")
    pq = pc[(pc.dataset == "pathmnist") & (pc.method == "qpie")].ovr_auc
    check(pq.min(), "0.38", "Path QPIE per-class min")
    check(pq.max(), "0.55", "Path QPIE per-class max")
    adipose = pc[(pc.dataset == "pathmnist") & (pc["class"] == 0)].set_index("method").ovr_auc
    for m, printed in (("frqi", "0.99"), ("pca8_angle", "0.90"), ("pca16_amp", "0.60"),
                       ("pca32_amp", "0.61"), ("qpie", "0.45")):
        check(adipose[m], printed, f"adipose {m}")

    runs = pd.read_csv(RES / "dev_runs.csv")
    best = runs[(runs.dataset == "pathmnist") & (runs.method == "qpie")].best_epoch
    assert ((best >= 2) & (best <= 17)).sum() == 4                # "four of five ... epochs 2-17"


def test_table2_resources():
    r = pd.read_csv(RES / "resources.csv").set_index("method")
    printed = {"pca16_amp": (4, 6, 48, 14, 24, 38), "pca32_amp": (5, 5, 50, 30, 25, 55),
               "pca8_angle": (8, 3, 48, 0, 24, 24), "qpie": (10, 2, 40, 1022, 20, 1042),
               "frqi": (11, 2, 44, 1024, 22, 1046)}
    for m, (n, L, P, prep, ans, tot) in printed.items():
        assert tuple(r.loc[m, ["n_qubits", "layers", "circuit_params", "prep_cnot", "ansatz_cnot", "total_cnot"]]) \
            == (n, L, P, prep, ans, tot), m
    audit = {a["representation"]: a["state_preparation"].get("gate_types", {}).get("CNOT", 0)
             for a in json.loads((ROOT / "artifacts" / "runs" / "_resource_audit.json").read_text())}
    assert {k: audit[k] for k in ("pca16_amp", "pca32_amp", "qpie", "frqi")} == \
        {"pca16_amp": 28, "pca32_amp": 60, "qpie": 1022, "frqi": 2046}           # Table S10, generic routine


def test_supplementary_text():
    s = json.loads((RES / "summary_statistics.json").read_text())
    check(s["friedman_chi2"], "6.667", "Friedman statistic (SI)")
    ro = pd.read_csv(RES / "readout_recovered_summary.csv").set_index(["dataset", "method"]).loc["pathmnist"]
    ratio = ro.loc[["pca16_amp", "pca32_amp", "pca8_angle"], "readout_sd_mean"] / ro.loc["qpie", "readout_sd_mean"]
    assert 20 <= ratio.min() and ratio.max() <= 30                 # "20-30 times less than the PCA arms"
    pc = pd.read_csv(RES / "test_per_class_auc.csv")
    path = pc[pc.dataset == "pathmnist"].pivot(index="class", columns="method", values="ovr_auc")
    check(path.loc[0, "pca32_logreg"], "0.99", "Table S9 adipose, PCA32 LR")
    check(path.loc[6, "pca16_amp"], "0.84", "Table S9 normal mucosa, PCA16")
    check(path.loc[6, "pca32_amp"], "0.85", "Table S9 normal mucosa, PCA32")
    check(path.loc[6, "pca32_logreg"], "0.54", "Table S9 normal mucosa, PCA32 LR")
    runs = pd.read_csv(RES / "dev_runs.csv")
    q = runs[runs.family == "quantum"]
    assert (q.epochs_run == 64).sum() == 43 and (q.epochs_run == 200).sum() == 20 and (q.best_epoch < 50).sum() == 43
    assert len(q) == 150 and len(runs) == 240
    # Sect. S10: fidelity between opposite coordinates at |z| = 3
    check(np.cos(np.pi * np.tanh(1.0)) ** 2, "0.536", "angle-map fidelity")
    # Fig. S6 caption: median RMS circuit angle of the QPIE-style checkpoints
    rms = {ds: np.median([np.sqrt(np.mean(C.load_checkpoint(C.qrun(ds, "qpie", r) / "best_model.pt")
                                          ["state_dict"]["quantum.weights"] ** 2)) for r in range(5)])
           for ds in DS}
    check(rms["pathmnist"], "0.23", "median RMS angle, Path QPIE")
    others = [v for k, v in rms.items() if k != "pathmnist"]
    check(min(others), "0.63", "median RMS angle, other tasks (low)")
    check(max(others), "0.80", "median RMS angle, other tasks (high)")


def test_figure4b_bound_on_the_example_images():
    """Fig. 4b / Sect. 3: after one ring at zero angles, |e_0| <= 0.021 for the 42 example images."""
    sp = json.loads((ROOT / "figures" / "assets" / "sample_provenance.json").read_text())["samples"]
    assert len(sp) == 42
    s = np.array([(-1) ** bin(k & 0b0111111111).count("1") for k in range(1024)])
    vals = []
    for e in sp:
        g = np.load(ROOT / "figures" / "assets" / "samples" / e["dataset"] /
                    f"{e['dataset']}_class{e['class_id']:02d}_train{e['index_zero_based']:06d}_gray.npy")
        x = np.zeros((32, 32))
        x[2:30, 2:30] = g
        vals.append(abs(np.mean(s * np.cos(np.pi * x.ravel()))))
    assert max(vals) <= 0.021
