# Reproduction guide

There are two levels of reproduction. Level 1 checks every reported number from the released outputs; Level 2 re-runs the experiment.

## Level 1: check the reported numbers (minutes, no images)

```bash
pip install -r requirements-analysis.txt
python tools/verify_checksums.py          # frozen files and released tables match CHECKSUMS.sha256
pytest -q                                 # tests on the released files (run them before rebuilding)
python analysis/collect_results.py        # rebuilds results/; asserts agreement with the pipeline summaries (~7 min)
python analysis/interpretability.py       # readout recovery, training curves
python analysis/make_si_tables.py         # supplementary/tables/*.tex
python analysis/verify_ring_routing.py    # exact circuit identities (NumPy only; add --all-repeats for all 150 models)
python analysis/make_figures.py           # all figures (pdflatex needed for Fig. 3 and Fig. S2)
python tools/compare_results.py           # rebuilt tables equal the released ones (bytes, or 1e-12 for round-off)
```

On Linux or macOS, `make all` runs the same sequence. The rebuilt `results/` and `supplementary/tables/` are byte-identical to the released files, except the readout-recovery values (`results/readout_recovered_*.csv`, `results/readouts_pathmnist.npz`): they come from small least-squares solves whose last digits depend on the CPU and BLAS build, and typically differ by about 1e-14. `tools/compare_results.py` accepts differences up to 1e-12 and reports them. Without Git (for example, from the Zenodo archive), copy `results/` and `supplementary/tables/` before rebuilding and pass that folder with `--released`. Rebuilt figures have the same content; their exact bytes depend on the installed fonts (the style asks for Liberation Sans, then DejaVu Sans).

| Output | Rebuilt from | Used in |
|---|---|---|
| `results/test_consensus.csv` | `artifacts/*/repeat_*/locked_test_predictions.npz` | Table 3, Fig. 5, Tables S4–S6, all test numbers |
| `results/test_contrasts.csv` | the same predictions, bootstrap seeds from `derive_seed` | Fig. 6, Table S7 |
| `results/dev_runs.csv`, `dev_summary.csv` | `dev_summary.json`, `history.csv`, `run_meta.json` | development numbers, Table S3, Fig. S4 |
| `results/quantum_ranks.csv`, `summary_statistics.json` | `test_consensus.csv`, `dev_summary.csv` | ranks, Friedman test, Spearman ρ, Fig. 5b, Fig. S3 |
| `results/resources.csv` | depth rule and the reference preparation counts | Table 2, Table S2 |
| `results/readout_recovered_*.csv`, `readouts_pathmnist.npz` | predictions + `best_model.pt` heads | Fig. 7a, Table S8, docs/interpretability.md |
| `results/test_per_class_auc.csv`, `test_prediction_distribution.csv` | consensus predictions | Fig. 7b, Tables S8–S9 |
| `results/training_curves.csv` | `history.csv` of every quantum run | Fig. S6 |

## Level 2: re-run the experiment (about a day of CPU time)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU build of PyTorch (Linux)
pip install -r requirements.txt                                         # PennyLane 0.45, lightning, medmnist 3.0.2
pytest -q tests/test_circuit_conventions.py tests/test_training_smoke.py   # environment sanity check (~2 min)
```

### Do not overwrite the frozen files

* **Do not run `scripts/00_make_manifests.py`** to check the manifests. It writes into `artifacts/manifests/`, and on Linux/macOS it writes LF line endings, so even identical content would no longer match the SHA-256 values in the freeze record (the originals have CRLF endings), and every later step would refuse to run. Use instead

  ```bash
  python tools/check_manifest_regeneration.py   # rebuilds the manifests in a temporary folder and compares them
  ```

* **Do not run `scripts/03_freeze_protocol.py`.** The freeze record is `artifacts/protocol_freeze.json`; re-running the script would replace it with a new timestamp.
* **Re-train in a separate copy of the repository.** The frozen configuration hash covers every setting, including `project.runs_root`, so the frozen protocol can only run while it writes to `artifacts/diagnostic_min50/`. A re-run therefore overwrites the released outputs in that copy; keep the original clone untouched for comparison.

### Development with the frozen configuration

```bash
python scripts/01_run_dev.py --config configs/diagnostic_min50.yaml --all
python scripts/02_summarize_dev.py
for d in pneumoniamnist octmnist bloodmnist tissuemnist pathmnist organamnist; do
  for r in 0 1 2 3 4; do
    python scripts/07_run_classical_dev.py --config configs/diagnostic_min50.yaml --dataset $d --repeat $r --all-models
  done
done
```

### Locked test

```bash
python scripts/04_confirm_locked_test_resumable.py --config configs/confirmation_frozen.yaml --unlock-test CONFIRM --all
python scripts/05_summarize_locked_test.py
python scripts/08_confirm_classical_locked_test.py --unlock-test CONFIRM --all
python scripts/09_summarize_classical_locked_test.py
python scripts/10_audit_locked_test_outputs.py
```

Notes:

* `configs/primary.yaml` is the **pilot** configuration (no epoch minimum). Its PneumoniaMNIST outputs are in `artifacts/runs/` and were never tested. Several scripts default to it, so always pass `--config` as above.
* Exact numerical agreement on another machine is not guaranteed. Floating-point differences in PennyLane, PyTorch or BLAS can change training trajectories; re-run results should agree closely but may not be bit-identical. None of the reported numbers depends on re-training: Level 1 rebuilds them from the released predictions.
* Not in the repository: the fitted classical models (`best_model.joblib`) and the fitted PCA/scaler objects of the PCA-based quantum runs (`representation.joblib`). Both are deterministic functions of the released manifests and code (`svd_solver="full"`), and all their per-image predictions are released. Joblib files are Python pickles; load them only from a source you trust.

## Environment used

* **Original run:** a single Windows workstation, CPU only, PennyLane and `pennylane-lightning` 0.45.x, `medmnist` 3.0.2. The exact versions of PyTorch, NumPy and scikit-learn were not recorded with the runs.
* **Verification of this release:** see [`environment/README.md`](../environment/README.md).
