# Software environments

| File | Purpose | Verified with |
|---|---|---|
| [`../requirements-analysis.txt`](../requirements-analysis.txt) | Check every reported number from the frozen artifacts (no PennyLane, no PyTorch, no MedMNIST download) | Python 3.11 and 3.13 (CI) |
| [`requirements-analysis-verified.txt`](requirements-analysis-verified.txt) | Exact versions used by the CI job that rebuilds `results/` and `supplementary/tables/` and compares them with the released files | Python 3.13, Linux |
| [`../requirements.txt`](../requirements.txt) | Full pipeline: training, freeze checks, locked test | PennyLane 0.45.1, pennylane-lightning 0.45.0, PyTorch 2.15.0, medmnist 3.0.2, scikit-learn 1.9.1, NumPy 2.5.5 on Python 3.13 (Linux): `tests/test_circuit_conventions.py` and `tests/test_training_smoke.py` pass |

## The original run

The 150 quantum and 90 classical fits were run on a single Windows workstation, CPU only, with PennyLane and `pennylane-lightning` 0.45.x and `medmnist` 3.0.2. The exact versions of PyTorch, NumPy and scikit-learn on that machine were not recorded with the runs. A training trajectory depends on floating-point details of PennyLane, PyTorch and BLAS, so a re-run in another environment should agree closely but is not guaranteed to be bit-identical (see [`../docs/reproduce.md`](../docs/reproduce.md)).

None of the reported numbers depends on re-training: every table, figure and statistic is rebuilt from the released per-image predictions and checkpoints. The rebuilt tables match the released ones byte for byte, except for round-off of about 1e-14 in the readout-recovery values, which depends on the CPU (`tools/compare_results.py`).
