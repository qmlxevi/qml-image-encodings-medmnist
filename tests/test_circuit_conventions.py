"""The NumPy re-implementation used by the analysis layer matches the PennyLane circuit that was trained.

analysis/verify_ring_routing.py (ring identities, light cones) and analysis/interpretability.py
(readout recovery) both rely on the gate and wire conventions of src/qmed/circuits.py. This test runs
the *actual* PennyLane model from src/qmed with trained checkpoints and compares it with the NumPy
simulation, so the conventions are checked rather than assumed.

Needs PennyLane (lightning.qubit) and PyTorch, i.e. the full environment in requirements.txt; it is
skipped in the lightweight analysis environment (requirements-analysis.txt).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pennylane")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import _common as C  # noqa: E402
import verify_ring_routing as V  # noqa: E402
from qmed.circuits import QuantumClassifier  # noqa: E402

KIND = {"pca16_amp": "state", "pca32_amp": "state", "pca8_angle": "angle", "qpie": "state", "frqi": "state"}
CASES = [(ds, m) for ds in ("pneumoniamnist", "pathmnist") for m in C.QUANTUM]


def _numpy_model(state, weights, H, b):
    n, L = state.size.bit_length() - 1, weights.shape[0]
    phi = V.ansatz(n, L, weights) @ state.astype(complex)
    e = np.array([V.expZ(phi, w, n) for w in range(4)])
    logits = H @ e + b
    p = np.exp(logits - logits.max())
    return e, p / p.sum()


def _angle_state(theta):
    psi = np.array([1.0 + 0j])
    for t in theta:   # wire 0 is the most significant bit
        psi = np.kron(psi, np.array([np.cos(t / 2), np.sin(t / 2)]))
    return psi


@pytest.mark.parametrize("ds,method", CASES)
def test_pennylane_circuit_matches_numpy_simulation(ds, method):
    rng = np.random.default_rng(7)
    sd = C.load_checkpoint(C.qrun(ds, method, 0) / "best_model.pt")["state_dict"]
    w, H, b = sd["quantum.weights"], sd["head.weight"], sd["head.bias"]
    L, n, _ = w.shape
    model = QuantumClassifier(n_qubits=n, input_kind=KIND[method], ansatz="ryrz_ring", layers=L,
                              n_classes=H.shape[0], batch_mode="loop", seed=0)
    with torch.no_grad():
        model.quantum.weights.copy_(torch.as_tensor(w))
        model.head.weight.copy_(torch.as_tensor(H))
        model.head.bias.copy_(torch.as_tensor(b))
    for _ in range(3):
        if KIND[method] == "state":
            x = rng.normal(size=2 ** n)
            x /= np.linalg.norm(x)
            state = x
        else:
            x = np.pi * np.tanh(rng.normal(size=n) / 3.0)
            state = _angle_state(x)
        with torch.no_grad():
            e_pl = model.quantum(torch.as_tensor(x)).numpy()
            p_pl = torch.softmax(model(torch.as_tensor(x[None, :])), dim=1).numpy()[0]
        e_np, p_np = _numpy_model(state, w, H, b)
        assert np.allclose(e_pl, e_np, atol=1e-10), (ds, method, e_pl, e_np)
        assert np.allclose(p_pl, p_np, atol=1e-10)


def test_readout_recovery_inverts_the_trained_model():
    """interpretability.recover_readouts assumes logits = H e + b; check it on the real model."""
    rng = np.random.default_rng(3)
    ds, method = "pathmnist", "frqi"
    sd = C.load_checkpoint(C.qrun(ds, method, 0) / "best_model.pt")["state_dict"]
    w, H, b = sd["quantum.weights"], sd["head.weight"], sd["head.bias"]
    L, n, _ = w.shape
    model = QuantumClassifier(n_qubits=n, input_kind="state", ansatz="ryrz_ring", layers=L,
                              n_classes=H.shape[0], batch_mode="loop", seed=0)
    with torch.no_grad():
        model.quantum.weights.copy_(torch.as_tensor(w))
        model.head.weight.copy_(torch.as_tensor(H))
        model.head.bias.copy_(torch.as_tensor(b))
    x = rng.normal(size=(4, 2 ** n))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    with torch.no_grad():
        e_true = model.quantum(torch.as_tensor(x)).numpy()
        p = torch.softmax(model(torch.as_tensor(x)), dim=1).numpy()
    A = np.c_[H, -np.ones(len(b))]
    sol = np.linalg.lstsq(A, (np.log(p) - b).T, rcond=None)[0]
    assert np.allclose(sol[:4].T, e_true, atol=1e-9)
