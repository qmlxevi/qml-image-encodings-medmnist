# Paper map: where every reported element comes from

Every table, figure and in-text result of the article and of the Supplementary Information (SI), with the file that holds the value, the script that produces it and the test that checks it. All result files are rebuilt from `artifacts/` by the scripts named here; `tests/test_paper_values.py` compares the numbers printed in the manuscript (version V8) with the rebuilt values.

## Article

| Element | Values come from | Produced by | Checked by |
|---|---|---|---|
| Abstract (AUCs, ranks, Friedman p, 13 of 24 contrasts, SVM mean) | `results/test_consensus.csv`, `quantum_ranks.csv`, `summary_statistics.json`, `test_contrasts.csv` | `analysis/collect_results.py` | `tests/test_paper_values.py` |
| Table 1 (tasks, classes) | `data/medmnist_info.json`, `artifacts/manifests/` | MedMNIST metadata | `tests/test_integrity.py` (manifest sizes and roles) |
| Sect. 2.1 preprocessing | `src/qmed/preprocessing.py` | – | `tests/test_smoke.py` |
| Sect. 2.2 protocol, freeze, 150 + 90 fits | `artifacts/protocol_freeze.json`, every `run_meta.json`, `provenance/timeline.csv` | `scripts/00`, `03`, `04`, `08` | `tests/test_integrity.py`, `tests/test_provenance.py`, `tools/verify_checksums.py` |
| Sect. 2.3 encodings (Eqs. 1–3) | `src/qmed/preprocessing.py`, `src/qmed/circuits.py` | – | `tests/test_smoke.py` |
| Sect. 2.4 ansatz, depth rule (Eq. 4), Table 2 | `results/resources.csv`, `configs/diagnostic_min50.yaml` | `analysis/collect_results.py` | `tests/test_paper_values.py::test_table2_resources`, `tests/test_integrity.py` |
| Sect. 2.4 ring identities and light cones (trained angles) | exact simulation | `analysis/verify_ring_routing.py [--all-repeats]` | the script asserts every identity; `tests/test_ring_identities.py`; `tests/test_circuit_conventions.py` (PennyLane = NumPy) |
| Sect. 2.5 training rule, classical grids | `configs/diagnostic_min50.yaml`, `configs/classical.yaml`, `src/qmed/training.py` | – | `tests/test_training_smoke.py` (min-epoch rule), `tests/test_provenance.py` (classical config hash) |
| Sect. 2.6 consensus, bootstrap, Holm, Friedman | `results/test_contrasts.csv`, `summary_statistics.json` | `analysis/collect_results.py` (asserts the pipeline's intervals exactly) | `tests/test_integrity.py`, `tests/test_paper_values.py` |
| Sect. 2.6 readout recovery (residual 3 × 10⁻¹³) | `results/readout_recovered_runs.csv` | `analysis/interpretability.py` | `tests/test_paper_values.py`, `tests/test_circuit_conventions.py::test_readout_recovery_inverts_the_trained_model` |
| Fig. 1 | `figures/assets/samples/`, `sample_provenance.json` | `analysis/figures/fig1_tasks.py` | – |
| Fig. 2 | schematic | `analysis/figures/fig2_protocol.py` | – |
| Fig. 3 | schematic | `analysis/figures/Fig3_classifier.tex` (pdflatex) | – |
| Sect. 3, Fig. 4 (incl. \|Z₀\| ≤ 0.021) | `figures/assets/samples/*_gray.npy` | `analysis/figures/fig4_readout.py` | `tests/test_paper_values.py::test_figure4b_bound_on_the_example_images` |
| Table 3, Fig. 5, Sect. 4.1 | `results/test_consensus.csv`, `quantum_ranks.csv`, `summary_statistics.json`, `dev_summary.csv` | `analysis/collect_results.py`, `analysis/figures/fig5_discrimination.py` | `tests/test_paper_values.py` |
| Fig. 6, Sect. 4.2 | `results/test_contrasts.csv`, `dev_summary.csv`, `test_consensus.csv` | `analysis/collect_results.py`, `analysis/figures/fig6_contrasts.py` | `tests/test_paper_values.py::test_figure6_contrasts` |
| Fig. 7, Sect. 4.3 | `results/readout_recovered_summary.csv`, `test_per_class_auc.csv`, `test_prediction_distribution.csv`, `dev_runs.csv` | `analysis/interpretability.py`, `analysis/figures/fig7_readout_diagnostics.py` | `tests/test_paper_values.py` |
| Sect. 4.4 ranks and resources | `results/quantum_ranks.csv`, `summary_statistics.json`, `resources.csv`, `artifacts/runs/_resource_audit.json` | `analysis/collect_results.py`, `scripts/06_resource_audit.py` | `tests/test_paper_values.py` |
| Declarations: data and code availability | this repository and its Zenodo archive | – | `tools/verify_checksums.py` |

## Supplementary Information

| Element | Values come from | Produced by |
|---|---|---|
| Table S1, Sect. S1 | `data/medmnist_info.json` | MedMNIST metadata |
| Fig. S1 (timeline) | `provenance/timeline.csv` | `analysis/figures/supp_figs_timeline_curves.py` |
| Sect. S2 pilot statement (22 of 25 identical) | `artifacts/runs/`, `artifacts/diagnostic_min50/pneumoniamnist/` | `tests/test_provenance.py` |
| Table S2, Fig. S2 | `results/resources.csv`; schematic | `analysis/collect_results.py`; `analysis/figures/FigS2_circuit.tex` |
| Sect. S3 | exact simulation | `analysis/verify_ring_routing.py --all-repeats` |
| Tables S3–S7 | `results/dev_summary.csv`, `test_consensus.csv`, `quantum_ranks.csv`, `test_contrasts.csv` | `analysis/make_si_tables.py` → `supplementary/tables/` |
| Figs. S3–S5 | `results/` | `analysis/figures/supp_figs.py` |
| Tables S8–S9 | `results/readout_recovered_summary.csv`, `test_prediction_distribution.csv`, `test_per_class_auc.csv` | `analysis/make_si_tables.py` |
| Fig. S6 | `results/training_curves.csv` | `analysis/figures/supp_figs_timeline_curves.py` |
| Sects. S8–S11 | derivations; Table S10 generic counts from `artifacts/runs/_resource_audit.json` | `scripts/06_resource_audit.py` |

## Extra material (not in the article)

`figures/extra/Extra_cost_vs_auc.*` plots locked-test AUC against the reference CNOT count of Table 2 (`analysis/figures/extra_cost_vs_auc.py`).
