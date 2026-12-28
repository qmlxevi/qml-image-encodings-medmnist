"""End-to-end smoke test of the training code in src/qmed (synthetic data, no MedMNIST download).

Runs the unmodified training loop (qmed.training.train_quantum_model) for a few epochs on a tiny
synthetic problem and checks the files it writes and the early-stopping rule (no stop before
min_epochs). Needs PennyLane and PyTorch (requirements.txt); skipped otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("pennylane")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.circuits import QuantumClassifier  # noqa: E402
from qmed.training import train_quantum_model  # noqa: E402
from qmed.reproducibility import set_global_seed  # noqa: E402


def test_training_loop_runs_and_respects_min_epochs(tmp_path):
    set_global_seed(1)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(24, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.arange(24) % 2
    model = QuantumClassifier(n_qubits=4, input_kind="state", ansatz="ryrz_ring", layers=1,
                              n_classes=2, batch_mode="loop", seed=1)
    cfg = {"batch_size": 8, "max_epochs": 6, "min_epochs": 4, "learning_rate": 0.01,
           "patience": 1, "min_delta": 1e9, "monitor": "macro_auc"}   # min_delta: no epoch after 1 improves
    summary = train_quantum_model(model, x[:16], y[:16], x[16:], y[16:], cfg, tmp_path, seed=1)
    hist = pd.read_csv(tmp_path / "history.csv")
    assert summary["best_epoch"] == 1
    assert len(hist) == 4            # patience exhausted, but stopping is blocked until min_epochs
    for f in ("best_model.pt", "history.csv", "val_predictions.npz", "dev_summary.json"):
        assert (tmp_path / f).exists()
    assert json.loads((tmp_path / "dev_summary.json").read_text())["best_epoch"] == 1
