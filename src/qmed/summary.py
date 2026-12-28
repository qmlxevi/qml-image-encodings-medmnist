from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .experiment import enabled_representations, enabled_ansatze, run_dir
from .metrics import compute_metrics, stratified_bootstrap_delta
from .reproducibility import derive_seed

def summarize_dev(cfg: dict) -> pd.DataFrame:
    rows = []
    for flag in cfg["datasets"]:
        for rep in enabled_representations(cfg):
            for ansatz in enabled_ansatze(cfg):
                for r in range(int(cfg["sampling"]["n_repeats"])):
                    d = run_dir(cfg, flag, rep, ansatz, r)
                    p = d / "dev_summary.json"
                    if not p.exists():
                        continue
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    rows.append({
                        "dataset": flag, "representation": rep, "ansatz": ansatz,
                        "repeat": r, "best_epoch": obj["best_epoch"],
                        "train_seconds": obj["elapsed_train_seconds"],
                        **obj["val_metrics"],
                    })
    df = pd.DataFrame(rows)
    out = Path(cfg["project"]["runs_root"]) / "_summary_dev.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df

def consensus_test_predictions(cfg: dict, flag: str, rep: str, ansatz: str):
    probs = []
    y_ref = None
    for r in range(int(cfg["sampling"]["n_repeats"])):
        p = run_dir(cfg, flag, rep, ansatz, r) / "locked_test_predictions.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        z = np.load(p)
        y = z["y_true"].astype(int)
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y_ref, y):
            raise RuntimeError("Locked TEST labels differ across repetitions.")
        probs.append(z["probs"])
    return y_ref, np.mean(np.stack(probs, axis=0), axis=0)

def summarize_locked_test(cfg: dict):
    rows = []
    consensus = {}
    for flag in cfg["datasets"]:
        consensus[flag] = {}
        for rep in enabled_representations(cfg):
            for ansatz in enabled_ansatze(cfg):
                y, p = consensus_test_predictions(cfg, flag, rep, ansatz)
                key = f"{rep}__{ansatz}"
                consensus[flag][key] = (y, p)
                rows.append({
                    "dataset": flag, "method": key,
                    **compute_metrics(y, p),
                })

    df = pd.DataFrame(rows)
    root = Path(cfg["project"]["runs_root"])
    df.to_csv(root / "_summary_locked_test_consensus.csv", index=False)

    # Predeclared representation contrasts within each ansatz.
    comparisons = []
    pairs = [
        ("qpie", "pca16_amp"),
        ("frqi", "pca16_amp"),
        ("qpie", "pca32_amp"),
        ("frqi", "pca32_amp"),
    ]
    for flag in cfg["datasets"]:
        for ansatz in enabled_ansatze(cfg):
            for a, b in pairs:
                ka, kb = f"{a}__{ansatz}", f"{b}__{ansatz}"
                if ka not in consensus[flag] or kb not in consensus[flag]:
                    continue
                y, pa = consensus[flag][ka]
                yb, pb = consensus[flag][kb]
                if not np.array_equal(y, yb):
                    raise RuntimeError("Paired TEST labels mismatch.")
                seed = derive_seed(cfg["project"]["seed"], "bootstrap", flag, ka, kb)
                stat = stratified_bootstrap_delta(
                    y, pa, pb,
                    metric="macro_auc",
                    n_boot=int(cfg["confirmation"]["bootstrap_reps"]),
                    seed=seed,
                )
                margin = float(cfg["confirmation"]["equivalence_margin_auc"])
                comparisons.append({
                    "dataset": flag, "method_a": ka, "method_b": kb,
                    **stat,
                    "within_predeclared_equivalence_margin":
                        bool(stat["ci95_low"] >= -margin and stat["ci95_high"] <= margin),
                })
    comp = pd.DataFrame(comparisons)
    comp.to_csv(root / "_locked_test_paired_bootstrap.csv", index=False)
    return df, comp
