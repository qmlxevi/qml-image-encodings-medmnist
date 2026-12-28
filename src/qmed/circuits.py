from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

def weight_shape(ansatz: str, n_qubits: int, layers: int):
    if ansatz == "ryrz_ring":
        return (layers, n_qubits, 2)
    if ansatz == "strong":
        return (layers, n_qubits, 3)
    raise ValueError(ansatz)

def apply_ansatz(ansatz: str, weights, wires):
    if ansatz == "ryrz_ring":
        layers = weights.shape[0]
        for l in range(layers):
            for q, w in enumerate(wires):
                qml.RY(weights[l, q, 0], wires=w)
                qml.RZ(weights[l, q, 1], wires=w)
            if len(wires) > 1:
                for q in range(len(wires)):
                    qml.CNOT(wires=[wires[q], wires[(q + 1) % len(wires)]])
        return

    if ansatz == "strong":
        qml.StronglyEntanglingLayers(weights, wires=wires, imprimitive=qml.CNOT)
        return
    raise ValueError(ansatz)

class QuantumFeatureLayer(nn.Module):
    def __init__(
        self,
        n_qubits: int,
        input_kind: str,
        ansatz: str,
        layers: int,
        n_readout: int = 4,
        device_name: str = "lightning.qubit",
        diff_method: str = "adjoint",
        shots=None,
        batch_mode: str = "auto",
        seed: int = 0,
    ):
        super().__init__()
        if n_readout > n_qubits:
            raise ValueError("n_readout cannot exceed n_qubits")
        self.n_qubits = n_qubits
        self.input_kind = input_kind
        self.ansatz = ansatz
        self.layers = layers
        self.n_readout = n_readout
        self.batch_mode = batch_mode
        self._broadcast_supported = None

        wires = list(range(n_qubits))
        # First four wires are used consistently after a fully entangling ansatz.
        # FRQI places its color qubit LAST, so no representation gets a special
        # "color-wire" readout advantage.
        readout_wires = wires[:n_readout]
        dev = qml.device(device_name, wires=n_qubits, shots=shots)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def qnode(inputs, weights):
            if input_kind == "state":
                qml.StatePrep(inputs, wires=wires, normalize=False, validate_norm=False)
            elif input_kind == "angle":
                qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
            else:
                raise ValueError(f"Unknown input_kind={input_kind}")

            apply_ansatz(ansatz, weights, wires)
            return [qml.expval(qml.PauliZ(w)) for w in readout_wires]

        self.qnode = qnode

        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        shape = weight_shape(ansatz, n_qubits, layers)
        init = 0.05 * torch.randn(shape, generator=g, dtype=torch.float64)
        self.weights = nn.Parameter(init)

    @staticmethod
    def _stack_qnode_output(out):
        if isinstance(out, (tuple, list)):
            # Single sample -> scalars; batch -> each element is [B]
            return torch.stack(list(out), dim=-1)
        return out

    def _single(self, x):
        return self._stack_qnode_output(self.qnode(x, self.weights))

    def forward(self, x):
        # Force inputs and quantum outputs to use the same dtype
        # as the trainable quantum parameters.
        target_dtype = self.weights.dtype
        x = x.to(dtype=target_dtype)

        if x.ndim == 1:
            return self._single(x).to(dtype=target_dtype)

        if self.batch_mode == "loop":
            out = torch.stack(
                [self._single(row) for row in x],
                dim=0
            )
            return out.to(dtype=target_dtype)

        if self._broadcast_supported is not False:
            try:
                out = self._stack_qnode_output(
                    self.qnode(x, self.weights)
                )

                # Expected shape: [batch, n_readout].
                # Some devices/interfaces may return its transpose.
                if (
                        out.ndim == 2
                        and out.shape[0] == self.n_readout
                        and out.shape[1] == x.shape[0]
                ):
                    out = out.transpose(0, 1)

                if (
                        out.ndim == 2
                        and out.shape[0] == x.shape[0]
                ):
                    self._broadcast_supported = True
                    return out.to(dtype=target_dtype)

            except Exception:
                if self.batch_mode != "auto":
                    raise

                self._broadcast_supported = False

        out = torch.stack(
            [self._single(row) for row in x],
            dim=0
        )

        return out.to(dtype=target_dtype)

class QuantumClassifier(nn.Module):
    def __init__(
        self, n_qubits, input_kind, ansatz, layers, n_classes,
        n_readout=4, device_name="lightning.qubit", diff_method="adjoint",
        shots=None, batch_mode="auto", seed=0
    ):
        super().__init__()
        self.quantum = QuantumFeatureLayer(
            n_qubits=n_qubits,
            input_kind=input_kind,
            ansatz=ansatz,
            layers=layers,
            n_readout=n_readout,
            device_name=device_name,
            diff_method=diff_method,
            shots=shots,
            batch_mode=batch_mode,
            seed=seed,
        )
        torch.manual_seed(int(seed) + 1)
        self.head = nn.Linear(n_readout, n_classes, dtype=torch.float64)

    def forward(self, x):
        qfeatures = self.quantum(x)

        # Defensive dtype alignment between PennyLane output
        # and PyTorch linear head.
        qfeatures = qfeatures.to(
            dtype=self.head.weight.dtype
        )

        return self.head(qfeatures)

    def parameter_counts(self):
        q = int(self.quantum.weights.numel())
        h = int(sum(p.numel() for p in self.head.parameters()))
        return {"quantum_trainable": q, "classical_head_trainable": h, "total_trainable": q + h}
