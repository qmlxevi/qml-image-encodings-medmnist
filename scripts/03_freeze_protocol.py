import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmed.config import load_config
from qmed.freeze import freeze_protocol

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/primary.yaml")
args = p.parse_args()
cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
if cfg["confirmation"].get("enabled", False):
    raise SystemExit("Refusing to freeze while confirmation.enabled=true. Freeze before unblinding TEST.")
path = freeze_protocol(cfg)
print(f"Protocol frozen: {path}")
