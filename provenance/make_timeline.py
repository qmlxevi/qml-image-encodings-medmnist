#!/usr/bin/env python
"""Record the study timeline from file modification times of the ORIGINAL export.

Git does not preserve modification times, so this script was run once on the
untouched project export (10 Nov 2026) and its output, provenance/timeline.csv,
is committed. Times are local (CEST, UTC+2) as written by the authors' machine; the
protocol freeze carries its own UTC timestamp inside artifacts/protocol_freeze.json.

    python provenance/make_timeline.py /path/to/original/export
"""
import collections
import csv
import datetime as dt
import glob
import os
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent / "timeline.csv"


def span(pattern):
    files = glob.glob(str(src / pattern), recursive=True)
    t = [dt.datetime.fromtimestamp(os.path.getmtime(f)) for f in files]
    return (min(t), max(t), len(files)) if t else None


def per_dataset(pattern, depth):
    by = collections.defaultdict(list)
    for f in glob.glob(str(src / pattern)):
        by[Path(f).relative_to(src).parts[depth]].append(dt.datetime.fromtimestamp(os.path.getmtime(f)))
    return {k: (min(v), max(v), len(v)) for k, v in by.items()}


rows = []
def add(stage, item, s):
    if s:
        rows.append([stage, item, s[0].isoformat(timespec="seconds"), s[1].isoformat(timespec="seconds"), s[2]])

add("1 manifests", "all six TEST250/TRAIN500/VAL250 manifests", span("artifacts/manifests/*_manifest.csv"))
add("2 pilot", "PneumoniaMNIST development, primary.yaml (no epoch minimum); never tested",
    span("artifacts/runs/**/dev_summary.json"))
for ds, s in sorted(per_dataset("artifacts/diagnostic_min50/*/*/*/repeat_*/dev_summary.json", 2).items(),
                    key=lambda kv: kv[1][0]):
    add("3 quantum development (frozen rule)", ds, s)
add("4 protocol freeze", "config + manifest SHA-256 (protocol_freeze.json)", span("artifacts/protocol_freeze.json"))
add("5 classical development", "all six tasks", span("artifacts/classical_runs/*/*/repeat_*/dev_summary.json"))
add("6 confirmation patch", "confirmation config and classical test module created",
    span("apply_final_confirmation_patch.ps1"))
add("7 quantum locked test", "150 models scored once", span("artifacts/diagnostic_min50/*/*/*/repeat_*/locked_test_predictions.npz"))
add("8 classical locked test", "90 models scored once", span("artifacts/classical_runs/*/*/repeat_*/locked_test_predictions.npz"))
add("9 summaries", "consensus, bootstrap and classical summaries",
    span("artifacts/*/_*locked_test*.csv"))

rows.sort(key=lambda r: r[2])
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stage", "item", "first_local", "last_local", "n_files"])
    w.writerows(rows)
print(out)
for r in rows:
    print(" | ".join(map(str, r)))
