# Protocol, freeze and timeline

## Sampling

All draws use only the official MedMNIST split named:

| Role | Source split | Size per task | Drawn | Class balance |
|---|---|---|---|---|
| TRAIN500 | official train | 500 | 5 times (repetitions 0–4) | equal per-class counts up to rounding |
| VAL250 | official validation | 250 | 5 times | equal per-class counts up to rounding |
| TEST250 | official test | 250 | **once**, before any fitting | equal per-class counts up to rounding |

Remainders go to the lowest class ids (`qmed.data.class_quotas`). Seeds are derived from one base seed (`20270924`) by SHA-256 (`qmed.reproducibility.derive_seed`). Each repetition pairs its TRAIN draw, VAL draw and initialisation seed across all pipelines. Repetitions can share images, so they are repeated development draws, not independent cohorts. The manifests are in `artifacts/manifests/<task>_manifest.csv`.

## Training

| Setting | Value |
|---|---|
| Simulator | PennyLane `lightning.qubit`, exact expectations, adjoint gradients |
| Optimiser | Adam, learning rate 0.01, batch 32, cross-entropy |
| Epochs | **50 to 200.** Early stopping on validation macro-AUC (patience 15, minimum improvement 1e-4) could not stop a run before epoch 50 |
| Checkpoint | Highest validation macro-AUC over *all* epochs; a later epoch replaces the checkpoint only if it improves by more than 1e-4 (43 of 150 selected checkpoints come from before epoch 50) |
| Initialisation | Circuit angles 0.05 × N(0,1); head: PyTorch default; seeded per task and repetition |
| Classical controls | Raw-pixel logistic regression and PCA32 logistic regression ($C \in$ {0.01, 0.1, 1, 10}), raw-pixel RBF-SVM ($C \in$ {0.1, 1, 10}, γ ∈ {scale, 1e-3, 1e-2}, Platt probabilities); best by validation macro-AUC |

## Freeze and locked test

`scripts/03_freeze_protocol.py` writes `artifacts/protocol_freeze.json`. It holds the SHA-256 of the scientific configuration and of all six manifests, and a UTC timestamp. Opening the test set (`scripts/04_*`, `08_*`) requires all of the following:
- the freeze record exists;
- the current configuration hashes to the frozen value (with `confirmation.enabled` set back to false for the comparison);
- every manifest is unchanged;
- the command line contains `--unlock-test CONFIRM`.

Every run directory stores `config_hash`, `manifest_sha256` and a `test_was_accessed` flag. `tests/test_integrity.py` checks that every one of the 150 quantum runs carries the frozen hash.

The classical controls were developed after the freeze. Their grids live in `configs/classical.yaml`, which is not part of the hashed quantum configuration; instead every one of the 90 classical runs records `classical_config_hash` (the hash of `configs/classical.yaml`), the frozen quantum configuration hash and the frozen manifest hash, and `tests/test_provenance.py` checks all three. All 90 runs carry the same classical configuration hash.

## Timeline

The release preserves a timeline taken from the file timestamps of the original export (`provenance/timeline.csv`, local time CEST):

| When | What |
|---|---|
| 24 Sep 11:54–11:56 | Six manifests written; TEST250 indices fixed |
| 24 Sep 15:21–22:52 | **Pilot:** PneumoniaMNIST development with `primary.yaml`, no epoch minimum (`artifacts/runs/`). Four of its 25 runs stopped between epochs 19 and 40, and a 50-epoch minimum was then introduced. The pilot was **never tested** |
| 24 Sep 23:49 – 25 Sep 10:29 | PneumoniaMNIST development under the final rule (`diagnostic_min50.yaml`) |
| **25 Sep 12:44** | **Protocol freeze:** configuration and manifests hashed |
| 25 Sep 12:56–22:58 | Development of OCT, Blood, Tissue, Path and OrganA under the frozen hash |
| 26 Sep 08:00–08:03 | Classical development (90 fits) |
| 26 Sep 23:03 | Confirmation patch: `confirmation_frozen.yaml` (only `confirmation.enabled` changed) and the locked-test scripts created (`provenance/final_confirmation_patch/`); `qmed/summary.py`, which defines the 24 contrasts, was not touched |
| 26 Sep 23:07–23:10 | **Locked test:** 150 quantum and 90 classical models scored once |
| 26 Sep 23:10–23:27 | Consensus, bootstrap and classical summaries |

<p align="center"><img src="../figures/supplementary/FigS1_timeline.png" width="95%" alt="Timeline"></p>

The freeze therefore came **after** the PneumoniaMNIST development under the final rule and **before** development on the other five tasks. All six tasks ran under the same configuration (identical hash). The test set was opened only after every development run had finished.

Because the pilot and the final rule use the same seeds, their trajectories are identical until the pilot stops: 22 of the 25 PneumoniaMNIST runs selected exactly the same checkpoint under both rules, and the three that differ are pilot runs that stopped before epoch 50 (`tests/test_provenance.py`).

File timestamps are not cryptographic evidence. They are reported so the order of events can be inspected. For future studies, a public timestamp (a signed git tag or a Zenodo deposit of the freeze record before unblinding) would make the freeze independently verifiable.

## Consensus and endpoints

For each task and pipeline, the five repetition models score the same 250 images. Their class probabilities are averaged image by image. For the binary RBF-SVM, the ROC-AUC averages the signed decision functions instead, and the threshold metrics use the averaged probabilities. The primary endpoint is macro one-vs-rest ROC-AUC (positive-class score for PneumoniaMNIST).

## Paired contrasts

The 24 prespecified contrasts are QPIE-style and FRQI versus PCA16- and PCA32-amplitude, for each of the six tasks. Each contrast uses 2,000 paired resamples drawn within each class, with seeds derived per contrast. The intervals are nominal, unadjusted 95% percentile intervals; equivalence would require the whole interval inside ±0.02 AUC. As a post hoc sensitivity analysis, `analysis/collect_results.py` computes:
- two-sided bootstrap p-values from the same resamples;
- their Holm adjustment across the 24 contrasts;
- for comparison, the normal-approximation version used in earlier drafts.

Both adjusted versions retain the same eight contrasts.
