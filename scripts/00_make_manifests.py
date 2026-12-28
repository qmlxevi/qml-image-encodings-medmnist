import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.data import build_manifests

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/primary.yaml")
p.add_argument("--no-download", action="store_true")
args = p.parse_args()

cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
paths = build_manifests(cfg, download=not args.no_download)
for x in paths:
    print(x)
