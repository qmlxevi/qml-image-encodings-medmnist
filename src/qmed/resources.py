from __future__ import annotations
import math
import numpy as np
import pennylane as qml

from .circuits import apply_ansatz, weight_shape

def representative_input(rep_name: str, n_qubits: int, input_kind: str):
    """
    Deterministic non-degenerate representative input for resource decomposition.

    A uniform state is deliberately avoided because it can simplify unusually
    strongly and would underestimate generic state-preparation cost.
    """
    if input_kind == "angle":
        return np.linspace(-0.7, 0.9, n_qubits, dtype=float)

    dim = 2 ** n_qubits

    if rep_name == "frqi":
        # n_qubits = n_position + 1, with color qubit last.
        n_pix = dim // 2
        intensity = np.linspace(0.001, 0.999, n_pix, dtype=float)
        theta = 0.5 * np.pi * intensity
        x = np.stack([np.cos(theta), np.sin(theta)], axis=-1).reshape(-1)
        return x / np.linalg.norm(x)

    if rep_name == "qpie":
        x = np.linspace(0.001, 1.0, dim, dtype=float)
        return x / np.linalg.norm(x)

    # PCA-amplitude reference: allow signed real amplitudes.
    x = np.sin(np.arange(1, dim + 1, dtype=float) * 0.731)
    return x / np.linalg.norm(x)

def logical_resource_summary(rep_name, input_kind, n_qubits, ansatz, layers, n_readout=4):
    """
    Logical resource audit. This intentionally reports state preparation separately.

    For state-vector encodings, simulator StatePrep is NOT treated as a free hardware
    operation. The returned dictionary contains a separate generic exact-state-preparation
    estimate using PennyLane's Möttönen preparation when possible.
    """
    wires = list(range(n_qubits))
    x = representative_input(rep_name, n_qubits, input_kind)
    shape = weight_shape(ansatz, n_qubits, layers)
    weights = np.zeros(shape, dtype=float)

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def trainable_only(w):
        apply_ansatz(ansatz, w, wires)
        return [qml.expval(qml.Z(i)) for i in range(n_readout)]

    train_specs = qml.specs(trainable_only, level="device", compute_depth=True)(weights)
    tr = train_specs.resources

    out = {
        "representation": rep_name,
        "input_kind": input_kind,
        "n_qubits": int(n_qubits),
        "ansatz": ansatz,
        "layers": int(layers),
        "trainable_circuit": {
            "num_gates": int(tr.num_gates),
            "depth": int(tr.depth),
            "gate_types": dict(tr.gate_types),
            "gate_sizes": {str(k): int(v) for k, v in tr.gate_sizes.items()},
        },
    }

    if input_kind == "angle":
        # One RY per input feature/qubit before the variational block.
        out["state_preparation"] = {
            "method": "AngleEmbedding-RY",
            "logical_gates": int(n_qubits),
            "note": "Exact logical count; hardware decomposition depends on backend."
        }
    else:
        # Generic exact-state preparation upper/reference cost.
        # It is intentionally kept separate from the fast simulator initialization.
        try:
            ops = qml.MottonenStatePreparation.compute_decomposition(x, wires=wires)
            counts = {}
            for op in ops:
                counts[op.name] = counts.get(op.name, 0) + 1
            out["state_preparation"] = {
                "method": "MottonenStatePreparation-reference",
                "logical_gates_after_template_decomposition": int(len(ops)),
                "gate_types": counts,
                "note": (
                    "Generic exact state-preparation reference, not a claim that this is the "
                    "optimal specialized loader for QPIE/FRQI. Simulator StatePrep timing must "
                    "not be interpreted as hardware loading cost."
                ),
            }
        except Exception as e:
            out["state_preparation"] = {
                "method": "MottonenStatePreparation-reference",
                "error": repr(e),
            }
    return out
