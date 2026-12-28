import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.classical_confirmation import (
    summarize_classical_locked_test,
)

p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
args = p.parse_args()

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

verify_freeze(cfg)

df = summarize_classical_locked_test(cfg)

print("\nCLASSICAL CONSENSUS TEST METRICS\n")
print(df.to_string(index=False))
