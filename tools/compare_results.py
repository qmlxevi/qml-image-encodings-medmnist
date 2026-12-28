#!/usr/bin/env python
"""Compare rebuilt result tables with the released ones.

Run it after analysis/collect_results.py, analysis/interpretability.py and analysis/make_si_tables.py.
Every file in results/ and supplementary/tables/ must either be byte-identical to the released file or,
for numeric files, agree with it to 1e-12. The second case covers floating-point round-off: the
readout recovery solves small least-squares problems, and their last digits depend on the CPU and BLAS
build, so on other hardware those values typically differ by about 1e-14. Reported values (2-3
decimals) are unaffected.

The released files are read from Git (HEAD). Without Git, copy results/ and supplementary/tables/
somewhere before rebuilding and pass that folder:

    python tools/compare_results.py                       # in a Git clone
    python tools/compare_results.py --released D:/released   # folder holding results/ and supplementary/tables/
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["results", "supplementary/tables"]
TOL = 1e-12


def released_bytes(rel: str, released: Path | None) -> bytes | None:
    if released is not None:
        p = released / rel
        return p.read_bytes() if p.exists() else None
    out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True)
    return out.stdout if out.returncode == 0 else None


def max_diff_csv(a: bytes, b: bytes) -> float:
    x, y = pd.read_csv(io.BytesIO(a)), pd.read_csv(io.BytesIO(b))
    if list(x.columns) != list(y.columns) or x.shape != y.shape:
        return float("inf")
    num = x.select_dtypes("number").columns
    other = [c for c in x.columns if c not in num]
    if not x[other].astype(str).equals(y[other].astype(str)):
        return float("inf")
    if len(num) == 0:
        return 0.0
    return float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)), initial=0.0))


def max_diff_npz(a: bytes, b: bytes) -> float:
    x, y = np.load(io.BytesIO(a)), np.load(io.BytesIO(b))
    if sorted(x.files) != sorted(y.files):
        return float("inf")
    worst = 0.0
    for k in x.files:
        if x[k].shape != y[k].shape:
            return float("inf")
        if x[k].dtype.kind in "fc":
            worst = max(worst, float(np.max(np.abs(x[k] - y[k]), initial=0.0)))
        elif not np.array_equal(x[k], y[k]):
            return float("inf")
    return worst


def max_diff_json(a: bytes, b: bytes) -> float:
    def walk(u, v):
        if isinstance(u, dict) and isinstance(v, dict) and u.keys() == v.keys():
            return max([walk(u[k], v[k]) for k in u] or [0.0])
        if isinstance(u, list) and isinstance(v, list) and len(u) == len(v):
            return max([walk(p, q) for p, q in zip(u, v)] or [0.0])
        if isinstance(u, (int, float)) and isinstance(v, (int, float)) and not isinstance(u, bool):
            return abs(float(u) - float(v))
        return 0.0 if u == v else float("inf")
    return walk(json.loads(a), json.loads(b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--released", type=Path, help="folder with the released results/ and supplementary/tables/")
    args = ap.parse_args()
    n_same = n_close = 0
    failed = []
    for folder in FOLDERS:
        for p in sorted((ROOT / folder).rglob("*")):
            if not p.is_file() or p.name == "README.md":
                continue
            rel = p.relative_to(ROOT).as_posix()
            old = released_bytes(rel, args.released)
            new = p.read_bytes()
            if old is None:
                failed.append(f"NOT RELEASED  {rel}")
            elif old == new:
                n_same += 1
            else:
                kind = p.suffix.lower()
                diff = {".csv": max_diff_csv, ".npz": max_diff_npz, ".json": max_diff_json}.get(
                    kind, lambda a, b: float("inf"))(old, new)
                if diff <= TOL:
                    n_close += 1
                    print(f"round-off     {rel}   (max |diff| = {diff:.1e})")
                else:
                    failed.append(f"DIFFERENT     {rel}   (max |diff| = {diff:.3g})")
    for line in failed:
        print(line)
    print(f"{n_same} files byte-identical, {n_close} equal to within {TOL:g}, {len(failed)} different")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
