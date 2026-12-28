import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.experiment import (
    evaluate_locked_test, enabled_representations, enabled_ansatze
)

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/primary.yaml")
p.add_argument("--unlock-test", required=True, help='Must be exactly: CONFIRM')
p.add_argument("--dataset")
p.add_argument("--representation")
p.add_argument("--ansatz")
p.add_argument("--repeat", type=int)
p.add_argument("--all", action="store_true")
args = p.parse_args()

if args.unlock_test != "CONFIRM":
    raise SystemExit("Locked TEST remains sealed. Use --unlock-test CONFIRM only after protocol freeze.")

cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
if not cfg["confirmation"].get("enabled", False):
    raise SystemExit("Set confirmation.enabled: true ONLY after development is complete and frozen.")
verify_freeze(cfg)

if args.all:
    for d in cfg["datasets"]:
        for rname in enabled_representations(cfg):
            for aname in enabled_ansatze(cfg):
                for r in range(int(cfg["sampling"]["n_repeats"])):
                    print(f"TEST {d} {rname} {aname} repeat={r}", flush=True)
                    evaluate_locked_test(cfg, d, rname, aname, r)
else:
    if None in (args.dataset, args.representation, args.ansatz, args.repeat):
        p.error("Specify dataset/representation/ansatz/repeat or use --all")
    evaluate_locked_test(cfg, args.dataset, args.representation, args.ansatz, args.repeat)
