#!/usr/bin/env python
"""Rebuild every paper and supplementary figure from results/ (run collect_results.py and
interpretability.py first). Fig. 3 and Fig. S2 are TikZ and need pdflatex.

SOURCE_DATE_EPOCH fixes the timestamps that Matplotlib and pdfTeX would otherwise embed, so that
rebuilt PDFs are byte-identical to the released ones (same library versions assumed)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "figures"
ROOT = HERE.parents[1]
scripts = ["fig1_tasks.py", "fig2_protocol.py", "fig4_readout.py", "fig5_discrimination.py",
           "fig6_contrasts.py", "fig7_readout_diagnostics.py", "supp_figs.py", "supp_figs_timeline_curves.py",
           "extra_cost_vs_auc.py"]
ENV = {**os.environ, "SOURCE_DATE_EPOCH": "1790812800", "FORCE_SOURCE_DATE": "1"}   # 2026-10-01 00:00 UTC
for s in scripts:
    print(f"-> {s}", flush=True)
    subprocess.run([sys.executable, s], cwd=HERE, check=True, env=ENV)
if shutil.which("pdflatex"):
    for tex, out in [("Fig3_classifier.tex", ROOT / "figures" / "paper"),
                     ("FigS2_circuit.tex", ROOT / "figures" / "supplementary")]:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory", str(out), tex],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL, env=ENV)
        for ext in (".aux", ".log"):
            (out / tex.replace(".tex", ext)).unlink(missing_ok=True)
else:
    print("pdflatex not found: Fig3_classifier and FigS2_circuit were not rebuilt")
print("figures written to", ROOT / "figures")
