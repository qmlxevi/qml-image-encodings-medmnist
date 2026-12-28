#!/usr/bin/env python
"""Post hoc readout diagnostics from the frozen locked-test outputs.

What reaches the four Z readouts?  Each quantum model maps an image to four
expectations e(x) in [-1, 1]^4 and then to logits l = H e + b.  The pipeline
saved the softmax probabilities p = softmax(l) for every locked-test image and the
trained head (H, b) in best_model.pt.  Because softmax only removes a per-image
additive constant, the readout vector can be recovered exactly:

    log p_c - b_c = (H e)_c - k        for every class c,

a linear system in the five unknowns (e_0..e_3, k).  It has a unique solution
when [H, -1] has rank 5, i.e. for the four tasks with C >= 5 classes
(Blood, Tissue, Path, OrganA).  The residual is checked (< 1e-8).

Outputs (results/):
  readout_recovered_runs.csv   per run: readout spread and class structure
  readout_recovered_summary.csv  mean over the five repetitions
  readouts_pathmnist.npz       recovered readouts for every Path run (for figures)
  training_curves.csv          validation macro-AUC per epoch, every quantum run

This is an explanatory analysis performed after the test set was opened; it
refits nothing and changes no reported endpoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _common import (DATASETS, N_CLASSES, N_REPEATS, QUANTUM, RESULTS, load_checkpoint, qrun)

RECOVERABLE = [d for d in DATASETS if N_CLASSES[d] >= 5]


def recover_readouts(ds: str, method: str, r: int):
    sd = load_checkpoint(qrun(ds, method, r) / "best_model.pt")["state_dict"]
    H, b = sd["head.weight"], sd["head.bias"]
    z = np.load(qrun(ds, method, r) / "locked_test_predictions.npz")
    p, y = np.asarray(z["probs"], float), z["y_true"].astype(int)
    A = np.c_[H, -np.ones(len(b))]
    rhs = (np.log(p) - b).T
    sol, _, rank, _ = np.linalg.lstsq(A, rhs, rcond=None)
    resid = np.abs(A @ sol - rhs).max()
    if rank != 5 or resid > 1e-8:
        raise RuntimeError(f"readout not identifiable for {ds}/{method}/{r}: rank={rank}, resid={resid}")
    e = sol[:4].T
    if np.abs(e).max() > 1 + 1e-8:
        raise RuntimeError("recovered expectation outside [-1, 1]")
    return e, y, resid


def class_structure(e: np.ndarray, y: np.ndarray) -> float:
    """Fraction of total readout variance explained by class means (multivariate eta^2)."""
    mu = e.mean(0)
    St = ((e - mu) ** 2).sum()
    Sb = sum((y == c).sum() * ((e[y == c].mean(0) - mu) ** 2).sum() for c in np.unique(y))
    return float(Sb / St)


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, path_store = [], {}
    for ds in RECOVERABLE:
        for m in QUANTUM:
            for r in range(N_REPEATS):
                e, y, resid = recover_readouts(ds, m, r)
                rows.append({"dataset": ds, "method": m, "repeat": r, "max_residual": resid,
                             "readout_sd_mean": float(e.std(0).mean()),
                             "readout_range_mean": float((e.max(0) - e.min(0)).mean()),
                             "class_eta2": class_structure(e, y)})
                if ds == "pathmnist":
                    path_store[f"{m}_r{r}"] = e
                    path_store["y"] = y
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "readout_recovered_runs.csv", index=False)
    summ = (runs.groupby(["dataset", "method"], sort=False)
            [["readout_sd_mean", "readout_range_mean", "class_eta2"]].mean().reset_index())
    summ.to_csv(RESULTS / "readout_recovered_summary.csv", index=False)
    np.savez_compressed(RESULTS / "readouts_pathmnist.npz", **path_store)
    print(f"readouts recovered for {len(runs)} runs; max residual {runs.max_residual.max():.1e}")

    curves = []
    for ds in DATASETS:
        for m in QUANTUM:
            for r in range(N_REPEATS):
                h = pd.read_csv(qrun(ds, m, r) / "history.csv")
                curves.append(pd.DataFrame({"dataset": ds, "method": m, "repeat": r,
                                            "epoch": h.epoch, "train_loss": h.train_loss,
                                            "val_macro_auc": h.val_macro_auc}))
    pd.concat(curves).to_csv(RESULTS / "training_curves.csv", index=False)
    print("wrote readout diagnostics and training curves")


if __name__ == "__main__":
    main()
