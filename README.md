<p align="center"><img src="figures/logos_affiliations.jpg" width="760" alt="TecnoCampus, Universitat Pompeu Fabra, BCN MedTech, Barcelona Supercomputing Center, ICREA"></p>

# Quantum image representations for biomedical classification

[![verify](https://github.com/qmlxevi/qml-image-encodings-medmnist/actions/workflows/tests.yml/badge.svg)](https://github.com/qmlxevi/qml-image-encodings-medmnist/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25753116.svg)](https://doi.org/10.5281/zenodo.25753116)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

Code, frozen run outputs, results and Supplementary Information for

> **Quantum image representations for biomedical classification: a controlled six-task benchmark of discrimination and resource requirements.**
> Xavier Font Aragonès and Miguel A. González Ballester.
> Submitted to the *International Journal of Computer Assisted Radiology and Surgery* (CARS 2027).

A quantum classifier must first turn pixels into a quantum state, and that choice decides what the circuit can see. This repository compares **five ways of loading a medical image into qubits**. All five feed **one shared circuit family** with a similar trainable budget and are scored on **six MedMNIST tasks**. Each task was evaluated once, on a test set that was locked before any model was fitted.

<p align="center"><img src="figures/paper/Fig2_protocol.png" width="92%" alt="Study design and the five representation pipelines"></p>

## For reviewers: check the paper in about ten minutes

Nothing below needs MedMNIST images, a GPU, PyTorch or PennyLane.

```bash
pip install -r requirements-analysis.txt
python tools/verify_checksums.py         # 1. every frozen file is byte-identical to the release (SHA-256)
pytest -q                                # 2. freeze, provenance and paper-value tests (about one minute)
python analysis/collect_results.py       # 3. rebuild every table from the per-image predictions (~7 min)
python tools/compare_results.py          # 4. the rebuilt tables equal the released ones
```

Step 4 finds every table byte-identical except the three readout-recovery files, whose values come from small least-squares solves and can differ in the last digits (about 10⁻¹⁴) from one CPU to another; the tool accepts differences up to 10⁻¹². Every reported value is unaffected, and step 3 itself asserts agreement with the pipeline's own outputs to 10⁻¹².

What these steps establish:

| Claim in the paper | Evidence | Checked by |
|---|---|---|
| TEST250 was fixed before fitting and never changed | SHA-256 of the six manifests in `artifacts/protocol_freeze.json` | `tests/test_integrity.py`, `tools/verify_checksums.py` |
| All 150 quantum runs used the frozen configuration; all 90 classical runs used the frozen manifests | `config_hash`, `manifest_sha256` in every `run_meta.json` | `tests/test_integrity.py`, `tests/test_provenance.py` |
| The PneumoniaMNIST pilot was never tested | no locked-test file in `artifacts/runs/`, `test_was_accessed: false` | `tests/test_integrity.py` |
| Every table, contrast and statistic in the paper | per-image predictions → `results/` | `analysis/collect_results.py` (asserts agreement with the pipeline's own summaries), `tests/test_paper_values.py` |
| Ring-routing identities and full light cones, also for the trained angles of all 150 models | exact simulation | `analysis/verify_ring_routing.py --all-repeats` |
| The NumPy simulation used for these checks is the circuit that was trained | PennyLane vs NumPy with trained checkpoints | `tests/test_circuit_conventions.py` (full environment) |

A complete map from every table, figure and in-text number to the file and script behind it is in [docs/paper_map.md](docs/paper_map.md).

## Main findings

| | PCA16-amp | PCA32-amp | PCA8-angle | QPIE-style | FRQI | LR raw | LR PCA32 | RBF-SVM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qubits | 4 | 5 | 8 | 10 | 11 | – | – | – |
| Mean test AUC (6 tasks) | 0.743 | 0.760 | **0.794** | 0.736 | 0.782 | 0.803 | 0.799 | 0.864 |
| Mean rank (quantum arms) | 4.17 | 3.00 | **1.83** | 3.17 | 2.83 | – | – | – |
| Logical CNOTs (prep + ansatz) | 38 | 55 | **24** | 1042 | 1046 | – | – | – |

* **Representation choice is task-dependent.**
  * PCA8-angle has the best mean rank and comes within 0.01 mean AUC of two logistic-regression controls.
  * QPIE-style leads on OCT and kidney-cell microscopy.
  * No arm wins everywhere: the Friedman test gives p = 0.155.
* **The same family of circuits can fail.** On PathMNIST, QPIE-style reaches AUC 0.477, against 0.747 for FRQI.
  * QPIE-style sends 90% of the test images to a single class.
  * Its readouts barely change from image to image ([interpretability](docs/interpretability.md)).
* **Qubit count does not predict performance**, and **no quantum advantage is claimed.** A raw-pixel RBF-SVM is best on every task.

<p align="center"><img src="figures/paper/Fig7_readout_diagnostics.png" width="92%" alt="Readout diagnostics"></p>

## How the test set was kept locked

Times are local (CEST), taken from the file timestamps of the original export ([docs/protocol.md](docs/protocol.md), Supplementary Fig. S1):

1. **24 Sep 2026, 11:54** – all six manifests drawn, including the TEST250 indices.
2. **24 Sep, 15:21–22:52** – PneumoniaMNIST pilot without an epoch minimum. Four runs stopped between epochs 19 and 40, so a 50-epoch minimum was introduced. The pilot was never tested.
3. **24 Sep 23:49 – 25 Sep 10:29** – PneumoniaMNIST development under the final rule.
4. **25 Sep, 12:44** – protocol freeze: configuration and all six manifests hashed (SHA-256).
5. **25 Sep, 12:56–22:58** – development of the other five tasks under the frozen hash.
6. **26 Sep, 08:00** – classical development (90 fits; each run records the frozen hashes).
7. **26 Sep, 23:07–23:10** – the test set was scored once: 150 quantum and 90 classical models.

File timestamps are not cryptographic evidence; the hashes recorded in every run directory are what the tests check.

## Repository map

```text
├── src/qmed/                 the pipeline exactly as run (encodings, circuit, training, metrics, freeze)
├── scripts/00–10             manifests → development → freeze → locked test → summaries
├── configs/                  diagnostic_min50.yaml (FROZEN), confirmation_frozen.yaml, classical.yaml, primary.yaml (pilot)
├── artifacts/                frozen outputs: manifests, freeze record, checkpoints, per-image predictions (do not edit)
├── results/                  tidy tables rebuilt from artifacts/ (every number in the paper)
├── analysis/                 torch-free scripts: results, bootstrap, readout diagnostics, ring checks, figures, SI tables
├── figures/                  paper/ and supplementary/ (PDF + PNG), assets/ (42 MedMNIST examples), extra/, institutional logos
├── supplementary/            Supplementary Information (PDF + LaTeX source + generated tables)
├── docs/                     concepts, protocol, interpretability, reproduction, paper map, release checklist
├── provenance/               timeline, pre-freeze PneumoniaMNIST summary, the confirmation patch
├── data/                     MedMNIST metadata and source citations (images are not redistributed)
├── tools/                    checksum verification, safe manifest regeneration, release identifiers
├── environment/              verified software versions
├── tests/                    integrity, provenance, paper-value and circuit-convention tests (pytest)
└── CHECKSUMS.sha256          SHA-256 of every frozen file and released table
```

## Reproduction

* **Level 1 – check every reported number** (minutes, no images): the commands above, or `make verify` / `make all`. The rebuild of `results/` and the SI tables reproduces the released files exactly, apart from floating-point round-off in the readout-recovery values (step 4 above).
* **Level 2 – re-run the experiment** (about a day of CPU time): needs MedMNIST v2 (`medmnist==3.0.2` downloads it), PennyLane 0.45 with `lightning.qubit`, and PyTorch (`requirements.txt`). On one workstation CPU the 150 quantum fits logged about 12 hours of training time. Step-by-step commands, and what must *not* be re-run over the frozen files, are in [docs/reproduce.md](docs/reproduce.md).

## Documentation

* [docs/concepts.md](docs/concepts.md): the five encodings, the shared circuit and the readouts, in plain language.
* [docs/protocol.md](docs/protocol.md): sampling, freeze, locked test, consensus, bootstrap and the full timeline.
* [docs/interpretability.md](docs/interpretability.md): what reaches the four readouts, and why QPIE-style fails on pathology.
* [docs/reproduce.md](docs/reproduce.md): commands, environments, run times.
* [docs/paper_map.md](docs/paper_map.md): every table, figure and number of the paper, mapped to its source.
* [supplementary/Supplementary_Information.pdf](supplementary/Supplementary_Information.pdf): complete tables, derivations and diagnostics.
* [CHANGELOG.md](CHANGELOG.md): what changed between releases.

## Citation

Please cite the article and this archive (concept DOI [10.5281/zenodo.25753116](https://doi.org/10.5281/zenodo.25753116), which always resolves to the latest version; each release also has its own version DOI). GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). Please also cite MedMNIST v2 (Yang et al., *Scientific Data* 10, 41, 2023) and the source datasets listed in [`data/medmnist_sources.bib`](data/medmnist_sources.bib).

## Licences

* **Code** (`src/`, `scripts/`, `analysis/`, `tools/`, `tests/` and the scripts in `provenance/`): MIT, see [`LICENSE`](LICENSE).
* **Results, predictions, checkpoints, figures and documents:** CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
* **Third-party material:** the 42 example images in `figures/assets/samples/` are MedMNIST v2 training images (CC BY 4.0); `data/medmnist_info.json` is transcribed from the MedMNIST code (Apache-2.0); the institutional logos in `figures/logos_affiliations.jpg` belong to their institutions and are not covered by CC BY 4.0. Details in `LICENSE-DATA`.

## Authors

- **Xavier Font Aragonès** (corresponding author) — BCN MedTech, Department of Engineering, Universitat
  Pompeu Fabra, Barcelona; Parc Tecnològic TecnoCampus Mataró-Maresme, Universitat Pompeu Fabra,
  Mataró, Spain · font@tecnocampus.cat
- **Miguel A. González Ballester** — BCN MedTech, Department of Engineering, Universitat Pompeu
  Fabra; Barcelona Supercomputing Center; ICREA, Barcelona, Spain · ma.gonzalez@upf.edu

## Funding

This work is part of the María de Maeztu Units of Excellence Programme (CEX2021-001195-M), funded by MICIU/AEI/10.13039/501100011033. It is also supported by ERC Synergy Grant Zee-Zoom-Zap (grant agreement no. 101224844). Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Council Executive Agency. Neither the European Union nor the granting authority can be held responsible for them.

## How this repository was prepared

The experiment code in `src/` and `scripts/` is unchanged from the run that produced the results. The analysis layer, figures, tests, tools and documentation were written afterwards with help from a large language model (Claude, Anthropic); the authors checked them against the frozen outputs. `collect_results.py` reproduces the pipeline's own summaries before writing anything, and `tests/test_paper_values.py` compares the numbers printed in the manuscript with the rebuilt values.
