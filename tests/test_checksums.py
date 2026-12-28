"""Every frozen file and every released result table matches CHECKSUMS.sha256 byte for byte."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_checksums_match():
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "verify_checksums.py")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
