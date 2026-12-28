from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from .classical import classical_run_dir
from .data import load_role_from_manifest
from .metrics import compute_metrics
from .preprocessing import to_grayscale


CLASSICAL_MODELS = (
    "raw784_logreg",
    "raw784_rbf_svm",
    "pca32_logreg",
)


def _transform_with_saved_preprocessing(bundle: dict, x_gray: np.ndarray) -> np.ndarray:
    """
    Transform locked TEST using ONLY preprocessing objects fitted during DEV.
    Nothing is fitted here.
    """
    flat = x_gray.reshape(len(x_gray), -1).astype(np.float64)

    representation = bundle["representation"]
    scaler = bundle["scaler"]
    pca = bundle["pca"]

    if representation == "raw784":
        if pca is not None:
            raise RuntimeError("raw784 bundle unexpectedly contains PCA.")
        return scaler.transform(flat)

    if representation == "pca32":
        if pca is None:
            raise RuntimeError("pca32 bundle is missing fitted PCA.")
        z = pca.transform(flat)
        return scaler.transform(z)

    raise ValueError(f"Unknown saved classical representation: {representation}")


def _binary_svm_metrics(y_true, estimator, x_rep, probs):
    """
    Preserve the DEV metric definition:
      - hard metrics from estimator.predict()
      - ROC-AUC from decision_function()
    """
    pred = estimator.predict(x_rep)
    decision = np.asarray(estimator.decision_function(x_rep), dtype=float)

    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(
            f1_score(y_true, pred, average="macro", zero_division=0)
        ),
        "macro_auc": float(roc_auc_score(y_true, decision)),
    }
    return metrics, decision


def evaluate_classical_locked_test(cfg, flag: str, model_name: str, repeat: int):
    """
    Evaluate one already-selected classical DEV model on locked TEST250.

    No fitting, PCA refitting, scaler refitting, hyperparameter selection,
    threshold selection, or tuning occurs here.
    """
    if not cfg["confirmation"].get("enabled", False):
        raise RuntimeError(
            "Locked TEST is disabled. Use the frozen confirmation config."
        )

    if model_name not in CLASSICAL_MODELS:
        raise ValueError(f"Unknown classical model: {model_name}")

    out = classical_run_dir(cfg, flag, model_name, repeat)
    model_path = out / "best_model.joblib"
    meta_path = out / "run_meta.json"

    if not (model_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Development artifacts missing in {out}")

    bundle = joblib.load(model_path)

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    # Single locked TEST250 from the frozen manifest.
    xt, yt, _, _ = load_role_from_manifest(cfg, flag, "test", None)
    xt_g = to_grayscale(xt, cfg["image"]["grayscale_mode"])
    xt_r = _transform_with_saved_preprocessing(bundle, xt_g)

    estimator = bundle["estimator"]
    probs = np.asarray(estimator.predict_proba(xt_r), dtype=float)

    auc_scores = np.asarray([], dtype=float)

    if model_name == "raw784_rbf_svm" and len(np.unique(yt)) == 2:
        metrics, auc_scores = _binary_svm_metrics(
            yt, estimator, xt_r, probs
        )
    else:
        metrics = compute_metrics(yt, probs)

    np.savez_compressed(
        out / "locked_test_predictions.npz",
        y_true=np.asarray(yt, dtype=int),
        probs=probs,
        classes=np.asarray(estimator.classes_, dtype=int),
        auc_scores=auc_scores,
    )

    with (out / "locked_test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    meta["test_was_accessed"] = True
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    return metrics


def consensus_classical_test_predictions(
    cfg, flag: str, model_name: str
):
    probs = []
    auc_scores = []
    y_ref = None
    classes_ref = None

    for r in range(int(cfg["sampling"]["n_repeats"])):
        p = (
            classical_run_dir(cfg, flag, model_name, r)
            / "locked_test_predictions.npz"
        )
        if not p.exists():
            raise FileNotFoundError(p)

        z = np.load(p)
        y = z["y_true"].astype(int)
        pr = np.asarray(z["probs"], dtype=float)
        classes = z["classes"].astype(int)

        if y_ref is None:
            y_ref = y
            classes_ref = classes
        else:
            if not np.array_equal(y_ref, y):
                raise RuntimeError(
                    "Locked TEST labels differ across classical repetitions."
                )
            if not np.array_equal(classes_ref, classes):
                raise RuntimeError(
                    "Estimator class ordering differs across repetitions."
                )

        probs.append(pr)

        s = np.asarray(z["auc_scores"], dtype=float)
        if s.size:
            auc_scores.append(s)

    mean_probs = np.mean(np.stack(probs, axis=0), axis=0)

    return (
        y_ref,
        mean_probs,
        classes_ref,
        auc_scores,
    )


def summarize_classical_locked_test(cfg: dict):
    """
    Classical controls are reported separately from the preregistered
    quantum representation bootstrap contrasts.

    For binary RBF-SVM, ROC-AUC preserves the DEV definition by averaging
    decision-function scores across the five frozen repetitions. Accuracy,
    balanced accuracy, and macro-F1 use the five-repeat mean probabilities.
    """
    rows = []

    for flag in cfg["datasets"]:
        for model_name in CLASSICAL_MODELS:
            y, mean_probs, classes, auc_score_list = (
                consensus_classical_test_predictions(
                    cfg, flag, model_name
                )
            )

            if (
                model_name == "raw784_rbf_svm"
                and len(np.unique(y)) == 2
                and len(auc_score_list)
                == int(cfg["sampling"]["n_repeats"])
            ):
                mean_decision = np.mean(
                    np.stack(auc_score_list, axis=0),
                    axis=0,
                )

                pred = classes[np.argmax(mean_probs, axis=1)]

                metrics = {
                    "accuracy": float(
                        accuracy_score(y, pred)
                    ),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(y, pred)
                    ),
                    "macro_f1": float(
                        f1_score(
                            y,
                            pred,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "macro_auc": float(
                        roc_auc_score(y, mean_decision)
                    ),
                }
            else:
                metrics = compute_metrics(y, mean_probs)

            rows.append({
                "dataset": flag,
                "method": model_name,
                **metrics,
            })

    df = pd.DataFrame(rows)

    root = Path("artifacts") / "classical_runs"
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        root / "_summary_locked_test_consensus.csv",
        index=False,
    )
    return df
