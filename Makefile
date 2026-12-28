# Convenience targets (Linux/macOS). On Windows, run the commands shown in README.md directly.
PY ?= python

.PHONY: verify check results figures si ring ring-all test compare all

## verify: fastest complete check of the release (checksums + all tests), about one minute
verify: check test

## check: frozen files match CHECKSUMS.sha256
check:
	$(PY) tools/verify_checksums.py

## results: rebuild results/ from the frozen per-image predictions (about 7 minutes: 24 bootstraps)
results:
	$(PY) analysis/collect_results.py
	$(PY) analysis/interpretability.py
	$(PY) analysis/make_si_tables.py

## figures: rebuild every figure (pdflatex needed for Fig. 3 and Fig. S2)
figures:
	$(PY) analysis/make_figures.py

## si: compile the Supplementary Information PDF
si:
	cd supplementary && SOURCE_DATE_EPOCH=1790812800 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode Supplementary_Information.tex >/dev/null \
	  && SOURCE_DATE_EPOCH=1790812800 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode Supplementary_Information.tex >/dev/null \
	  && rm -f Supplementary_Information.aux Supplementary_Information.log Supplementary_Information.out Supplementary_Information.toc

## ring: exact circuit identities (about 2 minutes); ring-all: trained angles of all 150 models (about 8 minutes)
ring:
	$(PY) analysis/verify_ring_routing.py
ring-all:
	$(PY) analysis/verify_ring_routing.py --all-repeats

test:
	$(PY) -m pytest -q

## compare: rebuilt tables equal the released ones (bytes, or 1e-12 for least-squares round-off)
compare:
	$(PY) tools/compare_results.py

## all: check the release, rebuild everything, then compare the rebuild with the release
all: check test results figures compare
