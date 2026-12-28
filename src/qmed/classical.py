from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from pathlib import Path
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import (
    file_sha256,
    stable_json_hash,
    config_public_view,
)
from .data import load_role_from_manifest
from .metrics import compute_metrics
from .preprocessing import to_grayscale
from .reproducibility import derive_seed


def classical_run_dir(cfg, flag, model_name, repeat):
    return (
        Path("artifacts")
        / "classical_runs"
        / flag
        / model_name
        / f"repeat_{repeat:02d}"
    )


def _prepare_raw784(x_train_gray, x_val_gray):
    """
    Raw grayscale pixels.

    StandardScaler is fitted ONLY on TRAIN.
    """
    xtr = x_train_gray.reshape(len(x_train_gray), -1).astype(np.float64)
    xva = x_val_gray.reshape(len(x_val_gray), -1).astype(np.float64)

    scaler = StandardScaler()

    xtr_s = scaler.fit_transform(xtr)
    xva_s = scaler.transform(xva)

    return xtr_s, xva_s, {
        "scaler": scaler,
        "pca": None,
    }


def _prepare_pca32(x_train_gray, x_val_gray, seed):
    """
    PCA is fitted ONLY on TRAIN.
    The post-PCA StandardScaler is also fitted ONLY on TRAIN.
    """
    xtr = x_train_gray.reshape(len(x_train_gray), -1).astype(np.float64)
    xva = x_val_gray.reshape(len(x_val_gray), -1).astype(np.float64)

    pca = PCA(
        n_components=32,
        svd_solver="full",
        random_state=seed,
    )

    ztr = pca.fit_transform(xtr)
    zva = pca.transform(xva)

    scaler = StandardScaler()

    ztr_s = scaler.fit_transform(ztr)
    zva_s = scaler.transform(zva)

    return ztr_s, zva_s, {
        "scaler": scaler,
        "pca": pca,
    }


def _candidate_parameters(model_name, classical_cfg):

    if model_name == "raw784_logreg":
        return [
            {"C": float(c)}
            for c in classical_cfg[model_name]["C"]
        ]

    if model_name == "pca32_logreg":
        return [
            {"C": float(c)}
            for c in classical_cfg[model_name]["C"]
        ]

    if model_name == "raw784_rbf_svm":
        return [
            {
                "C": float(c),
                "gamma": gamma,
            }
            for c, gamma in itertools.product(
                classical_cfg[model_name]["C"],
                classical_cfg[model_name]["gamma"],
            )
        ]

    raise ValueError(f"Unknown classical model: {model_name}")


def _make_estimator(model_name, params, seed):

    if model_name in ("raw784_logreg", "pca32_logreg"):

        return LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=5000,
            random_state=seed,
        )

    if model_name == "raw784_rbf_svm":

        return SVC(
            kernel="rbf",
            C=params["C"],
            gamma=params["gamma"],
            probability=True,
            random_state=seed,
        )

    raise ValueError(model_name)


def run_classical_development(
    cfg,
    classical_cfg,
    flag,
    model_name,
    repeat,
):

    seed = derive_seed(
        cfg["project"]["seed"],
        flag,
        repeat,
        "classical",
    )

    # ---------------------------------------------------------
    # Load ONLY TRAIN and VAL from the existing frozen manifest.
    # TEST is never requested here.
    # ---------------------------------------------------------

    xtr, ytr, info, _ = load_role_from_manifest(
        cfg,
        flag,
        "train",
        repeat,
    )

    xva, yva, _, _ = load_role_from_manifest(
        cfg,
        flag,
        "val",
        repeat,
    )

    gray_mode = cfg["image"]["grayscale_mode"]

    xtr_g = to_grayscale(xtr, gray_mode)
    xva_g = to_grayscale(xva, gray_mode)

    # ---------------------------------------------------------
    # Representation
    # ---------------------------------------------------------

    if model_name in (
        "raw784_logreg",
        "raw784_rbf_svm",
    ):

        xtr_r, xva_r, preprocessing = _prepare_raw784(
            xtr_g,
            xva_g,
        )

        representation = "raw784"

    elif model_name == "pca32_logreg":

        xtr_r, xva_r, preprocessing = _prepare_pca32(
            xtr_g,
            xva_g,
            seed,
        )

        representation = "pca32"

    else:
        raise ValueError(model_name)

    # ---------------------------------------------------------
    # Small PREDECLARED validation grid.
    #
    # The model is always fitted on TRAIN500.
    # VAL250 is used only for model selection.
    # TEST is never touched.
    # ---------------------------------------------------------

    candidates = _candidate_parameters(
        model_name,
        classical_cfg,
    )

    best_score = -np.inf
    best_metrics = None
    best_params = None
    best_estimator = None
    best_probs = None

    rows = []

    start = time.perf_counter()

    print(
        f"\nClassical baseline: {model_name}"
        f" | TRAIN={len(ytr)}"
        f" | VAL={len(yva)}"
        f" | candidates={len(candidates)}",
        flush=True,
    )

    for i, params in enumerate(candidates, start=1):

        candidate_start = time.perf_counter()

        estimator = _make_estimator(
            model_name,
            params,
            seed,
        )

        estimator.fit(
            xtr_r,
            ytr,
        )

        probs = estimator.predict_proba(xva_r)

        if model_name == "raw784_rbf_svm" and len(np.unique(yva)) == 2:

            pred = estimator.predict(xva_r)
            decision = estimator.decision_function(xva_r)

            vm = {
                "accuracy": float(
                    accuracy_score(yva, pred)
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(yva, pred)
                ),
                "macro_f1": float(
                    f1_score(
                        yva,
                        pred,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "macro_auc": float(
                    roc_auc_score(
                        yva,
                        decision,
                    )
                ),
            }

        else:

            vm = compute_metrics(
                yva,
                probs,
            )

        score = vm[
            classical_cfg.get(
                "monitor",
                "macro_auc",
            )
        ]

        elapsed = (
            time.perf_counter()
            - candidate_start
        )

        row = {
            "candidate": i,
            **params,
            **vm,
            "elapsed_seconds": elapsed,
        }

        rows.append(row)

        print(
            f"[{i:02d}/{len(candidates):02d}] "
            f"{params} | "
            f"AUC={vm['macro_auc']:.4f} | "
            f"ACC={vm['accuracy']:.4f} | "
            f"F1={vm['macro_f1']:.4f} | "
            f"{elapsed:.2f}s",
            flush=True,
        )

        if score > best_score:

            best_score = float(score)

            best_metrics = vm

            best_params = params.copy()

            best_estimator = estimator

            best_probs = probs.copy()

    total_seconds = (
        time.perf_counter()
        - start
    )

    # ---------------------------------------------------------
    # Save everything.
    # ---------------------------------------------------------

    out = classical_run_dir(
        cfg,
        flag,
        model_name,
        repeat,
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = {
        "model_name": model_name,
        "representation": representation,
        "estimator": best_estimator,
        "scaler": preprocessing["scaler"],
        "pca": preprocessing["pca"],
    }

    joblib.dump(
        bundle,
        out / "best_model.joblib",
    )

    np.savez_compressed(
        out / "val_predictions.npz",
        y_true=np.asarray(
            yva,
            dtype=int,
        ),
        probs=np.asarray(
            best_probs,
            dtype=float,
        ),
    )

    pd.DataFrame(rows).to_csv(
        out / "grid_results.csv",
        index=False,
    )

    summary = {
        "best_val_monitor": best_score,
        "best_params": best_params,
        "elapsed_train_seconds": total_seconds,
        "val_metrics": best_metrics,
    }

    with (
        out / "dev_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            sort_keys=True,
        )

    manifest_path = (
        Path(
            cfg["project"][
                "manifests_root"
            ]
        )
        / f"{flag}_manifest.csv"
    )

    meta = {
        "dataset": flag,
        "model": model_name,
        "representation": representation,
        "repeat": int(repeat),
        "seed": int(seed),

        "manifest_sha256":
            file_sha256(manifest_path),

        "quantum_base_config_hash":
            stable_json_hash(
                config_public_view(cfg)
            ),

        "classical_config_hash":
            stable_json_hash(
                classical_cfg
            ),

        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),

        "test_was_accessed": False,

        "pca_fitted_on":
            "TRAIN_ONLY"
            if preprocessing["pca"] is not None
            else None,

        "scaler_fitted_on":
            "TRAIN_ONLY",
    }

    with (
        out / "run_meta.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            meta,
            f,
            indent=2,
            sort_keys=True,
        )

    print(
        "\nBEST"
        f" | {best_params}"
        f" | AUC={best_metrics['macro_auc']:.4f}"
        f" | ACC={best_metrics['accuracy']:.4f}"
        f" | F1={best_metrics['macro_f1']:.4f}"
        f" | total={total_seconds:.2f}s\n",
        flush=True,
    )

    return summary