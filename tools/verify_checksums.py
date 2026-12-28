#!/usr/bin/env python
"""Verify (or, for maintainers, rewrite) CHECKSUMS.sha256.

CHECKSUMS.sha256 lists the SHA-256 of every file of the frozen evidence and of the released result
tables, in the format of GNU coreutils, so it can also be checked without Python:

    sha256sum -c CHECKSUMS.sha256          # Linux
    shasum -a 256 -c CHECKSUMS.sha256      # macOS

Usage:
    python tools/verify_checksums.py           # verify; exit code 1 on any mismatch or missing file
    python tools/verify_checksums.py --write   # maintainers only: regenerate after an intended change

Covered: artifacts/, configs/, provenance/, data/, figures/assets/ (frozen, never edited) and results/
(rebuilt deterministically by analysis/collect_results.py and analysis/interpretability.py), except the
README.md files in those folders.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "CHECKSUMS.sha256"
COVERED = ["artifacts", "configs", "provenance", "data", "figures/assets", "results"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_DIRS = {"data/medmnist"}          # downloaded MedMNIST archives are not part of the release
SKIP_NAMES = {"README.md"}              # documentation inside these folders may be improved between releases


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def covered_files() -> list[Path]:
    files = []
    for top in COVERED:
        for p in sorted((ROOT / top).rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if (p.is_file() and p.name not in SKIP_NAMES and not SKIP_PARTS & set(p.parts)
                    and not any(rel.startswith(d + "/") for d in SKIP_DIRS)):
                files.append(p)
    return files


def write() -> None:
    lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in covered_files()]
    LIST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(lines)} checksums to {LIST.name}")


def verify() -> int:
    expected = {}
    for line in LIST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
    bad, missing = [], []
    for rel, digest in expected.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif sha256(p) != digest:
            bad.append(rel)
    extra = sorted({p.relative_to(ROOT).as_posix() for p in covered_files()} - set(expected))
    for rel in missing:
        print(f"MISSING  {rel}")
    for rel in bad:
        raw = (ROOT / rel).read_bytes()
        hint = ""
        if b"\r\n" not in raw and hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest() == expected[rel]:
            hint = "   <- CRLF line endings were converted to LF (see .gitattributes)"
        print(f"CHANGED  {rel}{hint}")
    for rel in extra:
        print(f"UNLISTED {rel}")
    n_ok = len(expected) - len(bad) - len(missing)
    print(f"{n_ok}/{len(expected)} files verified; {len(bad)} changed, {len(missing)} missing, {len(extra)} unlisted")
    return 1 if (bad or missing or extra) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="regenerate CHECKSUMS.sha256 (maintainers only)")
    args = ap.parse_args()
    if args.write:
        write()
    else:
        sys.exit(verify())
