"""Fast version of analysis/verify_ring_routing.py (checks 1, 2 and 4 on small registers)."""
import numpy as np

Z = np.diag([1.0, -1.0]).astype(complex)


def apply1(U, g, w, n):
    M = U.shape[1]
    T = U.reshape([2] * n + [M])
    return np.moveaxis(np.tensordot(g, T, axes=([1], [w])), 0, w).reshape(2 ** n, M)


def cnot(U, c, t, n):
    M = U.shape[1]
    T = U.reshape([2] * n + [M]).copy()
    idx = [slice(None)] * (n + 1)
    idx[c] = 1
    T[tuple(idx)] = np.flip(T[tuple(idx)], axis=t if t < c else t - 1)
    return T.reshape(2 ** n, M)


def ring(n):
    U = np.eye(2 ** n, dtype=complex)
    for w in range(n):
        U = cnot(U, w, (w + 1) % n, n)
    return U


def zstring(wires, n):
    O = np.eye(2 ** n, dtype=complex)
    for j in wires:
        O = apply1(O, Z, j, n)
    return O


def test_depth_rule():
    for n, L in [(4, 6), (5, 5), (8, 3), (10, 2), (11, 2)]:
        assert L == 25 // n and 40 <= 2 * n * L <= 50


def test_ring_parity_identities():
    for n in (4, 5, 6):
        U = ring(n)
        assert np.allclose(U.conj().T @ zstring([0], n) @ U, zstring(range(1, n), n))
        for w in (1, 2, 3):
            assert np.allclose(U.conj().T @ zstring([w], n) @ U, zstring(range(w + 1), n))


def test_frqi_position_readouts_are_zero_before_the_ansatz():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 16)                        # 4 position qubits + colour qubit last
    th = np.pi / 2 * x
    psi = np.zeros(32)
    psi[0::2], psi[1::2] = np.cos(th) / 4, np.sin(th) / 4
    p = (psi ** 2).reshape([2] * 5)
    for w in range(4):
        q = np.moveaxis(p, w, 0).reshape(2, -1).sum(1)
        assert abs(q[0] - q[1]) < 1e-12
