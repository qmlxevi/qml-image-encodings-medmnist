#!/usr/bin/env python
"""Regenerate the six manifests from MedMNIST into a temporary folder and compare them with the frozen ones.

Use this instead of scripts/00_make_manifests.py when checking the release: script 00 writes into
artifacts/manifests/ and would overwrite the frozen files (on Linux/macOS with LF line endings,
which no longer match the SHA-256 values in artifacts/protocol_freeze.json).

This tool never writes into artifacts/. It needs the full environment (requirements.txt) and
downloads the six MedMNIST archives (about 460 MB) into data/medmnist/ unless they are present.

    python tools/check_manifest_regeneration.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config  # noqa: E402
from qmed.data import build_manifests  # noqa: E402


def main() -> int:
    cfg = load_config(ROOT / "configs" / "diagnostic_min50.yaml")
    freeze = json.loads((ROOT / "artifacts" / "protocol_freeze.json").read_text())
    cfg["project"]["data_root"] = str(ROOT / cfg["project"]["data_root"])
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        cfg["project"]["manifests_root"] = tmp
        for new in build_manifests(cfg, download=True):
            new = Path(new)
            frozen = ROOT / "artifacts" / "manifests" / new.name
            a = frozen.read_bytes().replace(b"\r\n", b"\n")
            b = new.read_bytes().replace(b"\r\n", b"\n")
            same = a == b
            sha_crlf = hashlib.sha256(b.replace(b"\n", b"\r\n")).hexdigest()
            in_freeze = sha_crlf == freeze["manifest_sha256"][new.name.replace("_manifest.csv", "")]
            print(f"{new.name:28s} identical content: {same}   CRLF bytes match the freeze hash: {in_freeze}")
            ok &= same and in_freeze
    print("all manifests regenerate exactly" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
