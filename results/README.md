# Results tables (rebuilt by `analysis/collect_results.py` and `analysis/interpretability.py`)

| File | Content |
|---|---|
| `test_consensus.csv` | locked-test macro-AUC, accuracy, balanced accuracy and macro-F1 of the five-model consensus, 6 tasks × 8 models |
| `test_single_model.csv` | the same metrics for each of the five repetition models |
| `test_contrasts.csv` | 24 paired bootstrap contrasts: Δ, 95% interval, bootstrap and normal-approximation p, Holm-adjusted p |
| `test_per_class_auc.csv` | one-vs-rest AUC per class (multiclass tasks) |
| `test_prediction_distribution.csv` | share of test images in the most frequent predicted class; normalised prediction entropy |
| `dev_runs.csv` / `dev_summary.csv` | validation metrics per run / mean and SD, best epoch, epochs run |
| `quantum_ranks.csv` | mean rank and leave-one-task-out range of the quantum arms |
| `summary_statistics.json` | Friedman χ², p, Kendall W, Spearman ρ between development and test, mean AUCs |
| `resources.csv` | qubits, layers, circuit parameters, reference CNOT counts |
| `readout_recovered_runs.csv` / `_summary.csv` | readout spread and class structure (η²) for the four tasks with C ≥ 5 |
| `readouts_pathmnist.npz` | recovered readouts of every PathMNIST run |
| `training_curves.csv` | validation macro-AUC and training loss per epoch, all 150 quantum runs |
