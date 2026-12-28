#!/usr/bin/env python
"""Rebuild every number reported in the paper from the frozen artifacts.

Reads only ``artifacts/`` (manifests, per-run JSON/CSV/NPZ outputs, checkpoints)
and writes tidy CSV/JSON tables to ``results/``. No model is refitted and no
MedMNIST image is needed.

    python analysis/collect_results.py            # full run (about 5 min, bootstrap)
    python analysis/collect_results.py --fast     # skip the bootstrap recomputation
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score

from _common import (ANSATZ, BASE_SEED, CLASSICAL, CONTRAST_PAIRS, DATASETS, DS_SHORT, LABEL,
                     N_CLASSES, N_REPEATS, QUANTUM, QUBITS, RESULTS, ART, compute_metrics,
                     crun, derive_seed, load_checkpoint, qrun, run_dir)

LAYERS = {4: 6, 5: 5, 8: 3, 10: 2, 11: 2}


# ----------------------------------------------------------------------------
# Development (validation) results
# ----------------------------------------------------------------------------
def dev_runs() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for m in QUANTUM + CLASSICAL:
            for r in range(N_REPEATS):
                d = run_dir(ds, m, r)
                s = json.loads((d / "dev_summary.json").read_text())
                meta = json.loads((d / "run_meta.json").read_text())
                row = {"dataset": ds, "method": m, "family": "quantum" if m in QUANTUM else "classical",
                       "repeat": r, "seed": meta["seed"],
                       "val_macro_auc": s["val_metrics"]["macro_auc"],
                       "val_accuracy": s["val_metrics"]["accuracy"],
                       "val_balanced_accuracy": s["val_metrics"]["balanced_accuracy"],
                       "val_macro_f1": s["val_metrics"]["macro_f1"],
                       "train_seconds": s["elapsed_train_seconds"]}
                if m in QUANTUM:
                    h = pd.read_csv(d / "history.csv")
                    row.update(best_epoch=s["best_epoch"], epochs_run=len(h),
                               n_qubits=meta["n_qubits"], layers=meta["layers"],
                               circuit_params=meta["parameter_counts"]["quantum_trainable"],
                               head_params=meta["parameter_counts"]["classical_head_trainable"])
                else:
                    row.update(best_params=json.dumps(s["best_params"], sort_keys=True))
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Locked test: single-model and five-model consensus
# ----------------------------------------------------------------------------
def load_test(ds, m, r):
    z = np.load(run_dir(ds, m, r) / "locked_test_predictions.npz")
    out = {"y": z["y_true"].astype(int), "p": np.asarray(z["probs"], float)}
    if m in CLASSICAL:
        out["classes"] = z["classes"].astype(int)
        out["dec"] = np.asarray(z["auc_scores"], float)
    return out


def consensus(ds, m):
    """Five-model consensus exactly as in qmed.summary / qmed.classical_confirmation."""
    runs = [load_test(ds, m, r) for r in range(N_REPEATS)]
    y = runs[0]["y"]
    assert all(np.array_equal(y, x["y"]) for x in runs)
    p = np.mean([x["p"] for x in runs], axis=0)
    score = p  # what ROC-AUC is computed on
    if m == "raw784_rbf_svm" and N_CLASSES[ds] == 2:
        score = np.mean([x["dec"] for x in runs], axis=0)   # signed decision function
    return y, p, score


def consensus_metrics(y, p, score, ds):
    pred = p.argmax(1)
    if score.ndim == 1:
        auc = roc_auc_score(y, score)
    elif N_CLASSES[ds] == 2:
        auc = roc_auc_score(y, score[:, 1])
    else:
        auc = roc_auc_score(y, score, multi_class="ovr", average="macro", labels=np.arange(N_CLASSES[ds]))
    return {"macro_auc": auc, "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}


def test_tables():
    single, cons, perclass, share = [], [], [], []
    for ds in DATASETS:
        for m in QUANTUM + CLASSICAL:
            for r in range(N_REPEATS):
                met = json.loads((run_dir(ds, m, r) / "locked_test_metrics.json").read_text())
                single.append({"dataset": ds, "method": m, "repeat": r, **met})
            y, p, score = consensus(ds, m)
            cm = consensus_metrics(y, p, score, ds)
            cons.append({"dataset": ds, "method": m, **cm})
            C = N_CLASSES[ds]
            pred = p.argmax(1)
            counts = np.bincount(pred, minlength=C) / len(pred)
            ent = -np.sum(counts[counts > 0] * np.log(counts[counts > 0])) / np.log(C)
            share.append({"dataset": ds, "method": m, "top_class": int(counts.argmax()),
                          "top_class_share": float(counts.max()),
                          "n_classes_predicted": int((counts > 0).sum()),
                          "prediction_entropy_norm": float(ent)})
            if C > 2:
                for c in range(C):
                    s = score[:, c]
                    perclass.append({"dataset": ds, "method": m, "class": c,
                                     "ovr_auc": roc_auc_score((y == c).astype(int), s)})
    return (pd.DataFrame(single), pd.DataFrame(cons), pd.DataFrame(perclass), pd.DataFrame(share))


# ----------------------------------------------------------------------------
# Paired, class-stratified bootstrap (identical resamples to the original run)
# ----------------------------------------------------------------------------
def _boot(args):
    ds, a, b = args
    y, pa, _ = consensus(ds, a)
    _, pb, _ = consensus(ds, b)
    ka, kb = f"{a}__{ANSATZ}", f"{b}__{ANSATZ}"
    seed = derive_seed(BASE_SEED, "bootstrap", ds, ka, kb)
    rng = np.random.default_rng(seed)
    by_class = {c: np.flatnonzero(y == c) for c in np.unique(y)}
    deltas = np.empty(2000)
    for i in range(2000):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class.values()])
        deltas[i] = (compute_metrics(y[idx], pa[idx])["macro_auc"]
                     - compute_metrics(y[idx], pb[idx])["macro_auc"])
    obs = compute_metrics(y, pa)["macro_auc"] - compute_metrics(y, pb)["macro_auc"]
    return ds, a, b, obs, deltas


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def contrasts(workers=8):
    jobs = [(ds, a, b) for ds in DATASETS for a, b in CONTRAST_PAIRS]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_boot, jobs))
    rows = []
    for ds, a, b, obs, d in out:
        lo, hi = np.percentile(d, [2.5, 97.5])
        # two-sided bootstrap p-value: twice the smaller tail mass on either side of zero
        p_boot = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
        p_boot = max(p_boot, 1 / len(d))
        se = (hi - lo) / 3.92
        p_norm = 2 * stats.norm.sf(abs(obs) / se)
        rows.append({"dataset": ds, "method_a": a, "method_b": b, "delta": obs,
                     "ci95_low": lo, "ci95_high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                     "inside_pm002": bool(lo >= -0.02 and hi <= 0.02),
                     "p_bootstrap": p_boot, "p_normal_approx": p_norm})
    df = pd.DataFrame(rows)
    df["p_holm_bootstrap"] = holm(df.p_bootstrap)
    df["p_holm_normal_approx"] = holm(df.p_normal_approx)
    return df


# ----------------------------------------------------------------------------
def ranks_and_friedman(cons: pd.DataFrame):
    q = cons[cons.method.isin(QUANTUM)].pivot(index="dataset", columns="method", values="macro_auc")
    q = q.loc[DATASETS, QUANTUM]
    rk = q.rank(axis=1, ascending=False)
    chi2, p = stats.friedmanchisquare(*[q[m].values for m in QUANTUM])
    n, k = q.shape
    W = chi2 / (n * (k - 1))
    loto = {m: [] for m in QUANTUM}
    for ds in DATASETS:
        sub = rk.drop(index=ds).mean()
        for m in QUANTUM:
            loto[m].append(sub[m])
    rank_tab = pd.DataFrame({"method": QUANTUM, "mean_rank": rk.mean().values,
                             "loto_min": [min(loto[m]) for m in QUANTUM],
                             "loto_max": [max(loto[m]) for m in QUANTUM],
                             "mean_auc": q.mean().values})
    return rank_tab, {"friedman_chi2": chi2, "df": k - 1, "p": p, "kendall_W": W, "n_tasks": n}


def resources():
    rows = []
    for m in QUANTUM:
        n = QUBITS[m]
        L = LAYERS[n]
        prep = 0 if m == "pca8_angle" else (2 ** 10 if m == "frqi" else 2 ** n - 2)
        rows.append({"method": m, "n_qubits": n, "layers": L, "circuit_params": 2 * n * L,
                     "readout": f"4/{n}", "prep_cnot": prep, "ansatz_cnot": n * L,
                     "total_cnot": prep + n * L})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip bootstrap recomputation")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    dev = dev_runs()
    dev.to_csv(RESULTS / "dev_runs.csv", index=False)
    devsum = (dev.groupby(["dataset", "method"], sort=False)
              .agg(val_auc_mean=("val_macro_auc", "mean"), val_auc_sd=("val_macro_auc", "std"),
                   best_epoch_median=("best_epoch", "median"), epochs_run_median=("epochs_run", "median"))
              .reset_index())
    devsum.to_csv(RESULTS / "dev_summary.csv", index=False)

    single, cons, perclass, share = test_tables()
    single.to_csv(RESULTS / "test_single_model.csv", index=False)
    cons.to_csv(RESULTS / "test_consensus.csv", index=False)
    perclass.to_csv(RESULTS / "test_per_class_auc.csv", index=False)
    share.to_csv(RESULTS / "test_prediction_distribution.csv", index=False)

    # Cross-check against the summaries written by the original pipeline
    orig_q = pd.read_csv(ART / "diagnostic_min50" / "_summary_locked_test_consensus.csv")
    orig_c = pd.read_csv(ART / "classical_runs" / "_summary_locked_test_consensus.csv")
    orig_q["method"] = orig_q.method.str.replace(f"__{ANSATZ}", "", regex=False)
    orig = pd.concat([orig_q, orig_c])
    chk = cons.merge(orig, on=["dataset", "method"], suffixes=("", "_orig"))
    worst = max(abs(chk[c] - chk[c + "_orig"]).max()
                for c in ["macro_auc", "accuracy", "balanced_accuracy", "macro_f1"])
    assert len(chk) == 48 and worst < 1e-12, f"consensus mismatch {worst}"
    print(f"consensus metrics reproduce the pipeline summaries (max |diff| = {worst:.1e})")

    rank_tab, fr = ranks_and_friedman(cons)
    rank_tab.to_csv(RESULTS / "quantum_ranks.csv", index=False)

    piv = cons.pivot(index="dataset", columns="method", values="macro_auc")
    dv = devsum.pivot(index="dataset", columns="method", values="val_auc_mean")
    qq = [(dv.loc[d, m], piv.loc[d, m]) for d in DATASETS for m in QUANTUM]
    rho = stats.spearmanr(*zip(*qq)).correlation
    summary = {**fr, "spearman_dev_vs_test_quantum": rho,
               "mean_auc": {m: float(piv[m].mean()) for m in QUANTUM + CLASSICAL}}
    (RESULTS / "summary_statistics.json").write_text(json.dumps(summary, indent=2))

    resources().to_csv(RESULTS / "resources.csv", index=False)

    if not args.fast:
        con = contrasts()
        orig_b = pd.read_csv(ART / "diagnostic_min50" / "_locked_test_paired_bootstrap.csv")
        for c in ["delta_a_minus_b", "ci95_low", "ci95_high"]:
            mine = {"delta_a_minus_b": "delta"}.get(c, c)
            assert np.allclose(con[mine].values, orig_b[c].values, atol=1e-12), c
        print("bootstrap intervals reproduce the pipeline output exactly")
        con.to_csv(RESULTS / "test_contrasts.csv", index=False)

    print(f"wrote tables to {RESULTS}")


if __name__ == "__main__":
    main()
