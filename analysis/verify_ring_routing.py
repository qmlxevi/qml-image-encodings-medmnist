"""Exact checks behind the shared-classifier claims (paper Sect. 2.4 and 3; Supplementary Sect. S3).

Exact NumPy state-vector/operator simulation of the shared ansatz:
  layer = R_Y then R_Z on every wire, then ordered CNOT ring 0->1, 1->2, ..., n-1->0
  wire 0 = most significant bit; readout = Z on wires 0..3.

1. Depth rule: L = floor(25/n) reproduces the depths used (6, 5, 3, 2, 2) and 2nL in [40, 50].
2. Ring identity (zero angles, one layer): U^dag Z_0 U = Z_1...Z_{n-1}, U^dag Z_w U = Z_0...Z_w (w = 1,2,3).
3. Light cones: with random angles at the deployed depth, U^dag Z_w U acts on all n wires.
4. FRQI routing: at zero angles one ring gives <Z_0> = N^-1 sum_k s_k cos(pi x_k), <Z_1..3> = 0.
5. Trained light cones: with the TRAINED angles of every task and arm, each measured wire's
   Heisenberg-picture observable acts on all n wires. By default repetition 0 of every task and arm
   (30 models); with --all-repeats all 150 trained models are checked.

The gate conventions match src/qmed/circuits.py (PennyLane: wire 0 is the most significant bit);
tests/test_circuit_conventions.py compares this NumPy ansatz with the PennyLane circuit when
PennyLane and PyTorch are installed.

Usage:
    python analysis/verify_ring_routing.py                 # NumPy only; about two minutes
    python analysis/verify_ring_routing.py --all-repeats   # all 150 trained models; about 8 minutes
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DATASETS, QUANTUM, QUBITS, load_checkpoint, qrun  # noqa: E402

rng = np.random.default_rng(0)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(p):
    return np.diag([np.exp(-1j * p / 2), np.exp(1j * p / 2)])


def apply1(U, g, w, n):
    """Left-multiply the (2^n x M) array U by single-qubit gate g on wire w."""
    M = U.shape[1]
    T = U.reshape([2] * n + [M])
    T = np.moveaxis(np.tensordot(g, T, axes=([1], [w])), 0, w)
    return T.reshape(2 ** n, M)


def cnot(U, c, t, n):
    M = U.shape[1]
    T = U.reshape([2] * n + [M]).copy()
    idx = [slice(None)] * (n + 1)
    idx[c] = 1
    T[tuple(idx)] = np.flip(T[tuple(idx)], axis=t if t < c else t - 1)
    return T.reshape(2 ** n, M)


def ansatz(n, L, angles=None):
    U = np.eye(2 ** n, dtype=complex)
    for layer in range(L):
        for w in range(n):
            th, ph = (0.0, 0.0) if angles is None else angles[layer, w]
            U = apply1(U, ry(th), w, n)
            U = apply1(U, rz(ph), w, n)
        for w in range(n):
            U = cnot(U, w, (w + 1) % n, n)
    return U


def op_on(g, w, n):
    return apply1(np.eye(2 ** n, dtype=complex), g, w, n)


def heisenberg_Z(U, w, n):
    return U.conj().T @ op_on(Z, w, n) @ U


def support(O, n, tol=1e-9):
    """Wires on which operator O acts nontrivially."""
    wires = []
    for j in range(n):
        T = np.moveaxis(O.reshape([2] * n + [2] * n), [j, n + j], [0, n]).reshape(2, 2 ** (n - 1), 2, 2 ** (n - 1))
        off = np.abs(T[0, :, 1, :]).max() + np.abs(T[1, :, 0, :]).max()
        diag = np.abs(T[0, :, 0, :] - T[1, :, 1, :]).max()
        if off > tol or diag > tol:
            wires.append(j)
    return wires


def z_string(wires, n):
    O = np.eye(2 ** n, dtype=complex)
    for j in wires:
        O = op_on(Z, j, n) @ O
    return O


def expZ(state, w, n):
    p = (np.abs(state) ** 2).reshape([2] * n)
    p = np.moveaxis(p, w, 0).reshape(2, -1)
    return p[0].sum() - p[1].sum()


pipelines = [("PCA16-amplitude", 4, 6), ("PCA32-amplitude", 5, 5), ("PCA8-angle", 8, 3),
             ("QPIE-style", 10, 2), ("FRQI", 11, 2)]


def main(all_repeats: bool = False) -> None:
    rng = np.random.default_rng(0)
    print("1. Depth rule")
    for name, n, L in pipelines:
        print(f"   {name:16s} n={n:2d} L={L} floor(25/n)={25 // n} 2nL={2 * n * L} nL={n * L}")
        assert L == 25 // n and 40 <= 2 * n * L <= 50

    print("2. Ring identity at zero angles, one layer")
    for n in (4, 5, 8):
        U = ansatz(n, 1)
        for w in range(4):
            target = list(range(1, n)) if w == 0 else list(range(w + 1))
            ok = np.allclose(heisenberg_Z(U, w, n), z_string(target, n))
            print(f"   n={n} w={w}: U^dag Z_{w} U = Z on wires {target}: {ok}")
            assert ok

    print("3. Light cones with random angles at the deployed depth")
    for name, n, L in pipelines:
        U = ansatz(n, L, rng.uniform(0, 2 * np.pi, (L, n, 2)))
        sizes = [len(support(heisenberg_Z(U, w, n), n)) for w in range(4)]
        print(f"   {name:16s} wires reached by Z_0..Z_3: {sizes} of {n}")
        assert sizes == [n] * 4

    print("4. FRQI routing through the closing CNOT (random image, zero angles, one layer)")
    n, N = 11, 1024
    x = rng.uniform(0, 1, N)
    theta = np.pi / 2 * x
    psi = np.zeros(2 * N, dtype=complex)
    psi[0::2] = np.cos(theta) / np.sqrt(N)  # wire 10 (colour) is the least significant bit
    psi[1::2] = np.sin(theta) / np.sqrt(N)
    print("   before ansatz, <Z_0..Z_3> =", [round(float(expZ(psi, w, n)), 12) for w in range(4)])
    phi = ansatz(n, 1) @ psi
    s = np.array([(-1) ** bin(k & 0b0111111111).count("1") for k in range(N)])  # parity of address bits on wires 1..9
    predicted = float(np.mean(s * np.cos(np.pi * x)))
    print(f"   after one ring, <Z_0> = {float(expZ(phi, 0, n)):.12f}  predicted {predicted:.12f}")
    print("   after one ring, <Z_1..Z_3> =", [round(float(expZ(phi, w, n)), 12) for w in (1, 2, 3)])
    assert np.isclose(expZ(phi, 0, n), predicted)

    repeats = range(5) if all_repeats else [0]
    label = "all five repetitions, 150 models" if all_repeats else "repetition 0 of every task and arm"
    print(f"5. Light cones with the trained angles ({label})")
    n_checked = 0
    for ds in DATASETS:
        out = []
        for m in QUANTUM:
            for r in repeats:
                w = load_checkpoint(qrun(ds, m, r) / "best_model.pt")["state_dict"]["quantum.weights"]
                n, L = QUBITS[m], w.shape[0]
                U = ansatz(n, L, w)
                sizes = [len(support(heisenberg_Z(U, k, n), n)) for k in range(4)]
                assert sizes == [n] * 4, (ds, m, r, sizes)
                n_checked += 1
            out.append(f"{m}:{n}/{n}")
        print(f"   {ds:15s} " + "  ".join(out))
    print(f"   trained models checked: {n_checked}")
    print("All checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-repeats", action="store_true", help="check the trained angles of all 150 models")
    main(ap.parse_args().all_repeats)
