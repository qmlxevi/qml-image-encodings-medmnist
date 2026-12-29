#!/usr/bin/env python
"""Fill in the GitHub owner, the Zenodo DOI and the release date everywhere they appear.

Placeholders used in the repository:
    https://github.com/OWNER/qml-image-encodings-medmnist     GitHub account or organisation
    10.5281/zenodo.XXXXXXX                                     Zenodo *concept* DOI ("Cite all versions")

Examples:
    python tools/set_release_identifiers.py --owner xfont --dry-run
    python tools/set_release_identifiers.py --owner xfont                                  # before v1.0.0
    python tools/set_release_identifiers.py --owner xfont --concept-doi 10.5281/zenodo.1234567   # after v1.0.0

The concept DOI exists only after the first GitHub release has been archived by Zenodo; see
docs/release_checklist.md for the order of steps.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["README.md", "CITATION.cff", "docs/release_checklist.md", "docs/reproduce.md", "docs/paper_map.md",
         "supplementary/Supplementary_Information.tex", "CHANGELOG.md"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", required=True, help="GitHub user or organisation that hosts the repository")
    ap.add_argument("--concept-doi", help="Zenodo concept DOI, e.g. 10.5281/zenodo.1234567")
    ap.add_argument("--release-date", default=dt.date.today().isoformat(), help="YYYY-MM-DD for CITATION.cff")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.concept_doi and not re.fullmatch(r"10\.5281/zenodo\.\d+", a.concept_doi):
        ap.error("--concept-doi must look like 10.5281/zenodo.1234567")

    for rel in FILES:
        p = ROOT / rel
        if not p.exists():
            continue
        text = p.read_bytes().decode("utf-8")      # keep each file's line endings (CRLF or LF) unchanged
        new = text.replace("github.com/OWNER/", f"github.com/{a.owner}/")
        if a.concept_doi:
            new = new.replace("10.5281/zenodo.XXXXXXX", a.concept_doi)
        if rel == "CITATION.cff":
            new = re.sub(r"^date-released: [^\r\n]*", f"date-released: {a.release_date}", new, flags=re.M)
            if a.concept_doi:
                new = re.sub(r"^# doi: [^\r\n]*", f'doi: "{a.concept_doi}"', new, flags=re.M)
        if new != text:
            n = sum(1 for x, y in zip(text.splitlines(), new.splitlines()) if x != y)
            print(f"{'would update' if a.dry_run else 'updated'} {rel} ({n} lines)")
            if not a.dry_run:
                p.write_bytes(new.encode("utf-8"))
    left = [rel for rel in FILES if (ROOT / rel).exists() and
            ("OWNER/" in (ROOT / rel).read_bytes().decode("utf-8") or
             "zenodo.XXXXXXX" in (ROOT / rel).read_bytes().decode("utf-8"))]
    if left and not a.dry_run:
        print("placeholders still present (expected until the concept DOI is known):", ", ".join(left))
    if not a.dry_run:
        print("Recompile the SI afterwards:  make si   (or run pdflatex twice in supplementary/)")


if __name__ == "__main__":
    main()
