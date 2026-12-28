from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch

from .config import file_sha256, stable_json_hash, config_public_view
from .data import load_role_from_manifest
from .preprocessing import (
    to_grayscale, fit_representation, save_representation, load_representation
)
from .reproducibility import derive_seed, set_global_seed
from .circuits import QuantumClassifier
from .training import train_quantum_model, predict_proba
from .metrics import compute_metrics

def enabled_representations(cfg):
    return [k for k, v in cfg["representations"].items() if v.get("enabled", False)]

def enabled_ansatze(cfg):
    return [k for k, v in cfg["ansatz"].items() if v.get("enabled", False)]

def run_dir(cfg, flag, rep_name, ansatz, repeat):
    return (
        Path(cfg["project"]["runs_root"])
        / flag / rep_name / ansatz / f"repeat_{repeat:02d}"
    )

def _n_classes(info):
    return len(info["label"])

def _make_model(cfg, rep, ansatz_name, n_classes, seed):
    n_qubits = int(rep.n_qubits)
    layers = int(cfg["ansatz"][ansatz_name]["layers_by_qubits"][str(n_qubits)])
    qcfg = cfg["quantum"]
    model = QuantumClassifier(
        n_qubits=n_qubits,
        input_kind=rep.kind,
        ansatz=ansatz_name,
        layers=layers,
        n_classes=n_classes,
        n_readout=int(qcfg["n_readout"]),
        device_name=qcfg["device"],
        diff_method=qcfg["diff_method"],
        shots=qcfg.get("shots"),
        batch_mode=qcfg.get("batch_mode", "auto"),
        seed=seed,
    )
    return model, layers

def run_development(cfg, flag, rep_name, ansatz_name, repeat):
    rep_cfg = cfg["representations"][rep_name]
    seed = derive_seed(
        cfg["project"]["seed"],
        flag,
        ansatz_name,
        repeat,
        "model_init"
    )
    set_global_seed(seed)

    xtr, ytr, info, _ = load_role_from_manifest(cfg, flag, "train", repeat)
    xva, yva, _, _ = load_role_from_manifest(cfg, flag, "val", repeat)
    gray_mode = cfg["image"]["grayscale_mode"]
    xtr_g = to_grayscale(xtr, gray_mode)
    xva_g = to_grayscale(xva, gray_mode)

    rep = fit_representation(
        rep_name, xtr_g, rep_cfg,
        pad_to=int(cfg["image"]["qimage_pad_to"]),
        seed=seed,
    )
    expected = int(rep_cfg["expected_qubits"])
    if rep.n_qubits != expected:
        raise RuntimeError(
            f"{rep_name}: computed {rep.n_qubits} qubits, expected {expected}"
        )

    xtr_r = rep.transform(xtr_g, pad_to=int(cfg["image"]["qimage_pad_to"]))
    xva_r = rep.transform(xva_g, pad_to=int(cfg["image"]["qimage_pad_to"]))

    out = run_dir(cfg, flag, rep_name, ansatz_name, repeat)
    out.mkdir(parents=True, exist_ok=True)
    save_representation(rep, out / "representation.joblib")

    model, layers = _make_model(cfg, rep, ansatz_name, _n_classes(info), seed)
    summary = train_quantum_model(
        model, xtr_r, ytr, xva_r, yva,
        cfg["training"], out, seed
    )

    mpath = Path(cfg["project"]["manifests_root"]) / f"{flag}_manifest.csv"
    meta = {
        "dataset": flag,
        "representation": rep_name,
        "ansatz": ansatz_name,
        "repeat": int(repeat),
        "seed": int(seed),
        "n_qubits": int(rep.n_qubits),
        "input_kind": rep.kind,
        "layers": int(layers),
        "n_classes": int(_n_classes(info)),
        "parameter_counts": model.parameter_counts(),
        "manifest_sha256": file_sha256(mpath),
        "config_hash": stable_json_hash(config_public_view(cfg)),
        "test_was_accessed": False,
    }
    with (out / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return summary

def evaluate_locked_test(cfg, flag, rep_name, ansatz_name, repeat):
    """
    Evaluate an already-frozen development checkpoint on the single locked TEST250.
    No fitting, PCA refitting, epoch selection, threshold selection, or tuning occurs here.
    """
    if not cfg["confirmation"].get("enabled", False):
        raise RuntimeError(
            "Locked test is disabled in config. Freeze the protocol first, then explicitly "
            "set confirmation.enabled: true."
        )

    out = run_dir(cfg, flag, rep_name, ansatz_name, repeat)
    ckpt_path = out / "best_model.pt"
    rep_path = out / "representation.joblib"
    meta_path = out / "run_meta.json"
    if not (ckpt_path.exists() and rep_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Development artifacts missing in {out}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    rep = load_representation(rep_path)

    xt, yt, info, _ = load_role_from_manifest(cfg, flag, "test", None)
    xt_g = to_grayscale(xt, cfg["image"]["grayscale_mode"])
    xt_r = rep.transform(xt_g, pad_to=int(cfg["image"]["qimage_pad_to"]))

    seed = int(meta["seed"])
    model, _ = _make_model(cfg, rep, ansatz_name, _n_classes(info), seed)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])

    probs = predict_proba(
        model, xt_r, batch_size=int(cfg["training"]["batch_size"])
    )
    metrics = compute_metrics(yt, probs)
    np.savez_compressed(
        out / "locked_test_predictions.npz",
        y_true=np.asarray(yt, dtype=int),
        probs=probs,
    )
    with (out / "locked_test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    meta["test_was_accessed"] = True
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return metrics
