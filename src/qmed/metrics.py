from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
)

def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]

    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    if n_classes == 2:
        out["macro_auc"] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        out["macro_auc"] = float(
            roc_auc_score(
                y_true, probs, multi_class="ovr", average="macro",
                labels=np.arange(n_classes)
            )
        )
    return out

def stratified_bootstrap_delta(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    metric: str = "macro_auc",
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict:
    y_true = np.asarray(y_true).astype(int)
    classes = np.unique(y_true)
    by_class = {c: np.flatnonzero(y_true == c) for c in classes}
    rng = np.random.default_rng(seed)
    deltas = []

    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(ix, size=len(ix), replace=True)
            for ix in by_class.values()
        ])
        ma = compute_metrics(y_true[idx], probs_a[idx])[metric]
        mb = compute_metrics(y_true[idx], probs_b[idx])[metric]
        deltas.append(ma - mb)

    deltas = np.asarray(deltas, dtype=float)
    obs = compute_metrics(y_true, probs_a)[metric] - compute_metrics(y_true, probs_b)[metric]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "metric": metric,
        "delta_a_minus_b": float(obs),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "bootstrap_reps": int(n_boot),
    }
