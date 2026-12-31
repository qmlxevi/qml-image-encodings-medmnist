# Changelog

All notable changes to this archive. Version numbers follow the GitHub releases archived on Zenodo; the concept DOI [10.5281/zenodo.25753116](https://doi.org/10.5281/zenodo.25753116) always resolves to the latest version.

**Frozen evidence never changes between versions.** The files under `artifacts/` (manifests, protocol freeze, checkpoints, per-image predictions) are byte-identical in every release and are listed in `CHECKSUMS.sha256`; analyses added later go to new folders.

## Unreleased

* Funding: the ERC Synergy Grant Zee-Zoom-Zap (grant agreement no. 101224844) is added to the README (new Funding section) and to the notes in `.zenodo.json`, as in the manuscript.
* ORCIDs of both authors in `CITATION.cff` and `.zenodo.json`.
* Code, frozen outputs and results are unchanged.

## v1.0.1 – Zenodo identifiers (submitted version)

Identifiers only. Code, frozen outputs and results are unchanged: every file listed in `CHECKSUMS.sha256` is identical to v1.0.0 (version DOI [10.5281/zenodo.25753117](https://doi.org/10.5281/zenodo.25753117)).

* The Zenodo concept DOI [10.5281/zenodo.25753116](https://doi.org/10.5281/zenodo.25753116) is filled in: README badge and Citation section, `CITATION.cff` (`doi`, `version`, `date-released`), this changelog, and the Supplementary Information, recompiled: the repository URL and DOI on its first page are its only change (the v1.0.0 PDF still showed the placeholder `OWNER` in the GitHub URL).
* `tools/set_release_identifiers.py` keeps each file's line endings (run on Windows it had converted LF files to CRLF).
* `docs/release_checklist.md`: the manuscript names the release whose Supplementary Information is submitted (v1.0.1).

## v1.0.0 – submitted version (IJCARS, CARS 2027)

First public release, accompanying the manuscript as submitted.

### Contents
* Experiment code exactly as run (`src/qmed/`, `scripts/00–10`) and all configurations.
* Frozen outputs: six manifests, the SHA-256 protocol freeze, 150 quantum checkpoints, per-epoch histories, per-image validation and locked-test predictions of 150 quantum and 90 classical models, the PneumoniaMNIST pilot (never tested), the pipeline's own summaries.
* Analysis layer that rebuilds every reported table, statistic and figure from these outputs without images, PyTorch or PennyLane.
* Supplementary Information (PDF and LaTeX source, with generated tables).

### Added during the pre-release review (17 Nov 2026)
* `.gitattributes`: switches Git's end-of-line conversion off. The freeze hashes cover the CRLF bytes of the manifests; without this, a push from Git for Windows would have broken every freeze check.
* `CHECKSUMS.sha256` and `tools/verify_checksums.py`: SHA-256 of every frozen file and released table, checkable with `sha256sum -c` or Python.
* Tests: `test_provenance.py` (classical runs carry the frozen manifests and configuration hashes; manifest seeds and class quotas follow the documented rule; initialisation seeds are paired across representations; pilot and final rule differ only where the pilot stopped early; helpful failure if Git rewrote line endings), `test_paper_values.py` (every result printed in the manuscript V8 equals the rebuilt value at its printed precision), `test_circuit_conventions.py` (the NumPy simulation used by the analysis reproduces the PennyLane circuit with trained checkpoints, and readout recovery inverts the real model), `test_training_smoke.py` (the training loop runs and respects the 50-epoch minimum), `test_checksums.py`.
* `analysis/verify_ring_routing.py --all-repeats`: the trained-angle light-cone check now covers all 150 models (previously repetition 0 only); all pass.
* `requirements.txt` for the full pipeline (it was referenced but missing), `environment/` with verified versions, `Makefile`, `tools/check_manifest_regeneration.py` (safe alternative to re-running `scripts/00` over the frozen manifests), `tools/set_release_identifiers.py`.
* Documentation: `docs/paper_map.md` (every element of the paper mapped to its source and test) and `docs/release_checklist.md`.
* Continuous integration: a pinned job that verifies the checksums, rebuilds every table and compares it with the released one (`tools/compare_results.py`: byte-identical, or within 1e-12 for the least-squares round-off of the readout-recovery values, which depends on the CPU), a job with current library versions, and a job that runs the PennyLane circuit tests.

### Changed during the pre-release review
* Supplementary Information: release identifiers in one place; identifying information for electronic supplementary material; Sect. S2 states the verified pilot/final-rule agreement (22 of 25 runs identical); Sect. S3 reports the trained-angle check for all 150 models; Table S9 gains the PCA32 logistic-regression column, and the text notes that it separates adipose at 0.99 versus 0.61 for PCA32-amplitude on the same coordinates; Fig. S6 caption median RMS angle corrected from 0.24 to 0.23 (the value in the checkpoints is 0.2346); a wrong cross-reference to Table S1 removed; table of contents spacing and the separation of Fig. S5 from its caption fixed; Sect. S12 lists what is and is not released.
* `docs/interpretability.md`: equation reference corrected (Eq. 6, not Eq. 9), median RMS angle 0.23, PCA32 logistic-regression column.
* `docs/reproduce.md`: warns not to re-run `scripts/00` or `scripts/03` over the frozen files; documents the omitted `*.joblib` files.
* `docs/protocol.md`, `provenance/README.md`, `artifacts/README.md`, `data/README.md`, `LICENSE-DATA`: classical configuration hash, the confirmation patch, the misleadingly named `provenance/pilot/` file, the Apache-2.0 origin of `data/medmnist_info.json`, and the luminance-converted example images.
* `figures/paper/Fig8_cost.*` moved to `figures/extra/Extra_cost_vs_auc.*`: the article has seven figures and reports these costs in Table 2. `analysis/figures/supp_figs_v7.py` renamed `supp_figs_timeline_curves.py`.
* `analysis/make_figures.py` sets `SOURCE_DATE_EPOCH`, so rebuilding PDF figures on the same machine gives identical files (their content is unchanged; only embedded timestamps differ from the earlier files). Across machines the bytes still depend on the installed fonts.
* `CITATION.cff` and `.zenodo.json` completed (abstract, references, data-archive DOI, submitted status, licence identifiers).
* `figures/assets/sample_provenance.json`: the membership note now records that 5 of the 42 example images also occur in a TRAIN500 draw (checked against the manifests).
* README: logos of the authors' institutions at the top and an Authors section, as in the authors' other repositories; Barcelona Supercomputing Center added to the second author's affiliation in `CITATION.cff` and `.zenodo.json`, as in the article.
