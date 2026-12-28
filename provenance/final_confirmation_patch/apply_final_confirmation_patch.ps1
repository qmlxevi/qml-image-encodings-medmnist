param(
    [string]$ProjectRoot = "."
)

$ErrorActionPreference = "Stop"
Set-Location $ProjectRoot

$required = @(
    ".\configs\diagnostic_min50.yaml",
    ".\scripts\04_confirm_locked_test.py",
    ".\scripts\05_summarize_locked_test.py",
    ".\src\qmed\classical.py",
    ".\src\qmed\freeze.py"
)

foreach ($p in $required) {
    if (-not (Test-Path $p)) {
        throw "Required file not found: $p"
    }
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backup = ".\backups\final_confirmation_patch_$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null

function Backup-IfExists([string]$Path) {
    if (Test-Path $Path) {
        $name = Split-Path $Path -Leaf
        Copy-Item $Path (Join-Path $backup $name) -Force
    }
}

Backup-IfExists ".\configs\confirmation_frozen.yaml"
Backup-IfExists ".\scripts\05_summarize_locked_test.py"
Backup-IfExists ".\scripts\04_confirm_locked_test_resumable.py"
Backup-IfExists ".\scripts\08_confirm_classical_locked_test.py"
Backup-IfExists ".\scripts\09_summarize_classical_locked_test.py"
Backup-IfExists ".\scripts\10_audit_locked_test_outputs.py"
Backup-IfExists ".\src\qmed\classical_confirmation.py"

Write-Host "Backups stored in: $backup" -ForegroundColor Cyan

# -------------------------------------------------------------------
# 1) Create confirmation config from the already-frozen DEV config.
#    The only intentional change is confirmation.enabled false -> true.
# -------------------------------------------------------------------
$srcConfig = ".\configs\diagnostic_min50.yaml"
$dstConfig = ".\configs\confirmation_frozen.yaml"
$lines = Get-Content $srcConfig

$inConfirmation = $false
$changed = $false
$outLines = foreach ($line in $lines) {
    if ($line -match '^confirmation:\s*$') {
        $inConfirmation = $true
        $line
        continue
    }

    if ($inConfirmation -and $line -match '^\S') {
        $inConfirmation = $false
    }

    if ($inConfirmation -and $line -match '^(\s*)enabled:\s*false\s*$') {
        $changed = $true
        "$($Matches[1])enabled: true"
    }
    else {
        $line
    }
}

if (-not $changed) {
    throw "Could not find 'confirmation: enabled: false' in $srcConfig"
}

Set-Content -Path $dstConfig -Value $outLines -Encoding UTF8

# -------------------------------------------------------------------
# 2) Add a SEPARATE classical locked-TEST module.
#    This does not touch or refit the development training code.
# -------------------------------------------------------------------
$classicalConfirmation = @'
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
'@

Set-Content -Path ".\src\qmed\classical_confirmation.py" -Value $classicalConfirmation -Encoding UTF8

# -------------------------------------------------------------------
# 3) Resumable quantum locked-TEST wrapper.
#    It calls the existing verified evaluate_locked_test() function.
# -------------------------------------------------------------------
$quantumWrapper = @'
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.experiment import (
    evaluate_locked_test,
    enabled_representations,
    enabled_ansatze,
)


def is_complete(cfg, flag, rep, ansatz, repeat):
    out = (
        Path(cfg["project"]["runs_root"])
        / flag
        / rep
        / ansatz
        / f"repeat_{repeat:02d}"
    )
    pred = out / "locked_test_predictions.npz"
    met = out / "locked_test_metrics.json"
    meta = out / "run_meta.json"

    if not (pred.exists() and met.exists() and meta.exists()):
        return False

    with meta.open("r", encoding="utf-8") as f:
        m = json.load(f)

    return bool(m.get("test_was_accessed", False))


p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
p.add_argument(
    "--unlock-test",
    required=True,
    help='Must be exactly: CONFIRM',
)
p.add_argument("--all", action="store_true")
p.add_argument("--dataset")
p.add_argument("--representation")
p.add_argument("--ansatz")
p.add_argument("--repeat", type=int)
args = p.parse_args()

if args.unlock_test != "CONFIRM":
    raise SystemExit(
        "Locked TEST remains sealed. Use --unlock-test CONFIRM only after protocol freeze."
    )

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

if not cfg["confirmation"].get("enabled", False):
    raise SystemExit(
        "confirmation.enabled must be true in the confirmation config."
    )

verify_freeze(cfg)

if args.all:
    for d in cfg["datasets"]:
        for rep in enabled_representations(cfg):
            for ansatz in enabled_ansatze(cfg):
                for r in range(int(cfg["sampling"]["n_repeats"])):
                    if is_complete(cfg, d, rep, ansatz, r):
                        print(
                            f"SKIP COMPLETE | {d} | {rep} | {ansatz} | repeat={r}",
                            flush=True,
                        )
                        continue

                    print(
                        f"TEST | {d} | {rep} | {ansatz} | repeat={r}",
                        flush=True,
                    )
                    evaluate_locked_test(
                        cfg, d, rep, ansatz, r
                    )
else:
    if None in (
        args.dataset,
        args.representation,
        args.ansatz,
        args.repeat,
    ):
        p.error(
            "Specify dataset/representation/ansatz/repeat or use --all"
        )

    if is_complete(
        cfg,
        args.dataset,
        args.representation,
        args.ansatz,
        args.repeat,
    ):
        print("Already complete; nothing to do.")
    else:
        evaluate_locked_test(
            cfg,
            args.dataset,
            args.representation,
            args.ansatz,
            args.repeat,
        )
'@

Set-Content -Path ".\scripts\04_confirm_locked_test_resumable.py" -Value $quantumWrapper -Encoding UTF8

# -------------------------------------------------------------------
# 4) Classical locked-TEST runner.
# -------------------------------------------------------------------
$classicalRunner = @'
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.classical import classical_run_dir
from qmed.classical_confirmation import (
    CLASSICAL_MODELS,
    evaluate_classical_locked_test,
)


def is_complete(cfg, flag, model_name, repeat):
    out = classical_run_dir(
        cfg, flag, model_name, repeat
    )

    pred = out / "locked_test_predictions.npz"
    met = out / "locked_test_metrics.json"
    meta = out / "run_meta.json"

    if not (pred.exists() and met.exists() and meta.exists()):
        return False

    with meta.open("r", encoding="utf-8") as f:
        m = json.load(f)

    return bool(m.get("test_was_accessed", False))


p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
p.add_argument(
    "--unlock-test",
    required=True,
    help='Must be exactly: CONFIRM',
)
p.add_argument("--all", action="store_true")
p.add_argument("--dataset")
p.add_argument("--model")
p.add_argument("--repeat", type=int)
args = p.parse_args()

if args.unlock_test != "CONFIRM":
    raise SystemExit(
        "Locked TEST remains sealed. Use --unlock-test CONFIRM only after protocol freeze."
    )

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

if not cfg["confirmation"].get("enabled", False):
    raise SystemExit(
        "confirmation.enabled must be true in the confirmation config."
    )

verify_freeze(cfg)

if args.all:
    for d in cfg["datasets"]:
        for model_name in CLASSICAL_MODELS:
            for r in range(int(cfg["sampling"]["n_repeats"])):
                if is_complete(
                    cfg, d, model_name, r
                ):
                    print(
                        f"SKIP COMPLETE | {d} | {model_name} | repeat={r}",
                        flush=True,
                    )
                    continue

                print(
                    f"TEST | {d} | {model_name} | repeat={r}",
                    flush=True,
                )
                evaluate_classical_locked_test(
                    cfg, d, model_name, r
                )
else:
    if None in (
        args.dataset,
        args.model,
        args.repeat,
    ):
        p.error(
            "Specify dataset/model/repeat or use --all"
        )

    if args.model not in CLASSICAL_MODELS:
        p.error(
            f"Unknown model. Choose one of: {CLASSICAL_MODELS}"
        )

    if is_complete(
        cfg,
        args.dataset,
        args.model,
        args.repeat,
    ):
        print("Already complete; nothing to do.")
    else:
        evaluate_classical_locked_test(
            cfg,
            args.dataset,
            args.model,
            args.repeat,
        )
'@

Set-Content -Path ".\scripts\08_confirm_classical_locked_test.py" -Value $classicalRunner -Encoding UTF8

# -------------------------------------------------------------------
# 5) Replace quantum summary launcher with a --config aware version.
#    The underlying qmed.summary implementation is left unchanged.
# -------------------------------------------------------------------
$quantumSummary = @'
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.summary import summarize_locked_test

p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
args = p.parse_args()

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

verify_freeze(cfg)

df, comp = summarize_locked_test(cfg)

print("\nCONSENSUS TEST METRICS\n")
print(df.to_string(index=False))

print("\nPAIRED STRATIFIED BOOTSTRAP\n")
print(comp.to_string(index=False))
'@

Set-Content -Path ".\scripts\05_summarize_locked_test.py" -Value $quantumSummary -Encoding UTF8

# -------------------------------------------------------------------
# 6) Classical consensus summary kept separate from confirmatory
#    quantum bootstrap contrasts.
# -------------------------------------------------------------------
$classicalSummary = @'
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.classical_confirmation import (
    summarize_classical_locked_test,
)

p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
args = p.parse_args()

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

verify_freeze(cfg)

df = summarize_classical_locked_test(cfg)

print("\nCLASSICAL CONSENSUS TEST METRICS\n")
print(df.to_string(index=False))
'@

Set-Content -Path ".\scripts\09_summarize_classical_locked_test.py" -Value $classicalSummary -Encoding UTF8

# -------------------------------------------------------------------
# 7) Post-unblinding read-only audit.
# -------------------------------------------------------------------
$auditScript = @'
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.experiment import (
    enabled_representations,
    enabled_ansatze,
)
from qmed.classical import classical_run_dir
from qmed.classical_confirmation import CLASSICAL_MODELS

cfg = load_config(ROOT / "configs/confirmation_frozen.yaml")

q_expected = (
    len(cfg["datasets"])
    * len(enabled_representations(cfg))
    * len(enabled_ansatze(cfg))
    * int(cfg["sampling"]["n_repeats"])
)

q_complete = 0
q_false = 0

for d in cfg["datasets"]:
    for rep in enabled_representations(cfg):
        for ansatz in enabled_ansatze(cfg):
            for r in range(int(cfg["sampling"]["n_repeats"])):
                out = (
                    Path(cfg["project"]["runs_root"])
                    / d
                    / rep
                    / ansatz
                    / f"repeat_{r:02d}"
                )
                pred = out / "locked_test_predictions.npz"
                met = out / "locked_test_metrics.json"
                meta = out / "run_meta.json"

                if pred.exists() and met.exists() and meta.exists():
                    with meta.open("r", encoding="utf-8") as f:
                        m = json.load(f)
                    if m.get("test_was_accessed", False):
                        q_complete += 1
                    else:
                        q_false += 1

c_expected = (
    len(cfg["datasets"])
    * len(CLASSICAL_MODELS)
    * int(cfg["sampling"]["n_repeats"])
)

c_complete = 0
c_false = 0

for d in cfg["datasets"]:
    for model_name in CLASSICAL_MODELS:
        for r in range(int(cfg["sampling"]["n_repeats"])):
            out = classical_run_dir(
                cfg, d, model_name, r
            )
            pred = out / "locked_test_predictions.npz"
            met = out / "locked_test_metrics.json"
            meta = out / "run_meta.json"

            if pred.exists() and met.exists() and meta.exists():
                with meta.open("r", encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("test_was_accessed", False):
                    c_complete += 1
                else:
                    c_false += 1

print("\n===== LOCKED TEST AUDIT =====")
print(
    f"Quantum complete:   {q_complete}/{q_expected}"
)
print(
    f"Classical complete: {c_complete}/{c_expected}"
)
print(
    f"Quantum artifacts with TEST flag still false:   {q_false}"
)
print(
    f"Classical artifacts with TEST flag still false: {c_false}"
)
'@

Set-Content -Path ".\scripts\10_audit_locked_test_outputs.py" -Value $auditScript -Encoding UTF8

# -------------------------------------------------------------------
# 8) Syntax checks only. These DO NOT access TEST.
# -------------------------------------------------------------------
python -m py_compile `
    .\src\qmed\classical_confirmation.py `
    .\scripts\04_confirm_locked_test_resumable.py `
    .\scripts\05_summarize_locked_test.py `
    .\scripts\08_confirm_classical_locked_test.py `
    .\scripts\09_summarize_classical_locked_test.py `
    .\scripts\10_audit_locked_test_outputs.py

if ($LASTEXITCODE -ne 0) {
    throw "Python syntax check failed."
}

Write-Host ""
Write-Host "===== PATCH COMPLETE =====" -ForegroundColor Green
Write-Host "Created: configs\confirmation_frozen.yaml"
Write-Host "Created: src\qmed\classical_confirmation.py"
Write-Host "Created: scripts\04_confirm_locked_test_resumable.py"
Write-Host "Updated: scripts\05_summarize_locked_test.py"
Write-Host "Created: scripts\08_confirm_classical_locked_test.py"
Write-Host "Created: scripts\09_summarize_classical_locked_test.py"
Write-Host "Created: scripts\10_audit_locked_test_outputs.py"
Write-Host ""
Write-Host "NO TEST DATA HAS BEEN ACCESSED BY THIS PATCH." -ForegroundColor Yellow
Write-Host "Next step: run the verification commands supplied in ChatGPT before unblinding TEST."
