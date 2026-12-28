# Frozen artifacts (do not edit)

```text
manifests/<task>_manifest.csv      every TRAIN/VAL/TEST image: role, repeat, source split, source index, label, seed
protocol_freeze.json               SHA-256 of the frozen configuration and of all six manifests, UTC timestamp
diagnostic_min50/                  FROZEN PROTOCOL: 6 tasks x 5 representations x 5 repetitions (150 quantum runs)
  <task>/<representation>/ryrz_ring/repeat_XX/
    best_model.pt                  selected checkpoint (circuit angles, linear head); the fitted PCA/scaler
                                   (representation.joblib) is omitted and is regenerable from the manifests
    history.csv                    per-epoch training loss and validation metrics
    val_predictions.npz            validation probabilities of the selected checkpoint
    dev_summary.json, run_meta.json  selection summary; seed, hashes, parameter counts, test_was_accessed
    locked_test_predictions.npz    per-image test probabilities (written once, after the freeze)
    locked_test_metrics.json
  _summary_locked_test_consensus.csv, _locked_test_paired_bootstrap.csv   pipeline outputs
classical_runs/                    90 classical runs; same layout, grid_results.csv per run
                                   (fitted best_model.joblib files are omitted: ~87 MB, regenerable)
                                   run_meta.json records classical_config_hash = hash of configs/classical.yaml
runs/                              PILOT: PneumoniaMNIST only, primary.yaml, no epoch minimum; never tested
FINAL_all6_quantum_150runs.csv     development (validation) summary written before the test was opened
FINAL_all6_classical_90runs.csv
```

Every file here is covered by `CHECKSUMS.sha256` (root folder); verify with `python tools/verify_checksums.py`. Many files have Windows (CRLF) line endings and the freeze hashes cover those exact bytes, so `.gitattributes` switches Git's end-of-line conversion off.

`.npz` files hold `y_true` and `probs`, rows in manifest order. Classical files add `classes` and, for the binary SVM, `auc_scores`, the decision function. `best_model.pt` can be read without PyTorch via `analysis/_common.load_checkpoint`.
