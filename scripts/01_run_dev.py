import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.experiment import (
    run_development, enabled_representations, enabled_ansatze
)

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/primary.yaml")
p.add_argument("--dataset")
p.add_argument("--representation")
p.add_argument("--ansatz")
p.add_argument("--repeat", type=int)
p.add_argument("--all", action="store_true")
args = p.parse_args()

cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)

if args.all:
    for d in cfg["datasets"]:
        for rname in enabled_representations(cfg):
            for aname in enabled_ansatze(cfg):
                for r in range(int(cfg["sampling"]["n_repeats"])):
                    print(f"DEV {d} {rname} {aname} repeat={r}", flush=True)
                    run_development(cfg, d, rname, aname, r)
else:
    missing = [k for k, v in {
        "--dataset": args.dataset,
        "--representation": args.representation,
        "--ansatz": args.ansatz,
        "--repeat": args.repeat,
    }.items() if v is None]
    if missing:
        p.error("Missing " + ", ".join(missing) + " (or use --all)")
    run_development(cfg, args.dataset, args.representation, args.ansatz, args.repeat)
