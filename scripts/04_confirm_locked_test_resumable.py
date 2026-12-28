import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.freeze import verify_freeze
from qmed.experiment import (
    evaluate_locked_test,
    enabled_representations,
    enabled_ansatze,
)


def is_complete(cfg, flag, rep, ansatz, repeat):
    out = (
        Path(cfg["project"]["runs_root"])
        / flag
        / rep
        / ansatz
        / f"repeat_{repeat:02d}"
    )
    pred = out / "locked_test_predictions.npz"
    met = out / "locked_test_metrics.json"
    meta = out / "run_meta.json"

    if not (pred.exists() and met.exists() and meta.exists()):
        return False

    with meta.open("r", encoding="utf-8") as f:
        m = json.load(f)

    return bool(m.get("test_was_accessed", False))


p = argparse.ArgumentParser()
p.add_argument(
    "--config",
    default="configs/confirmation_frozen.yaml",
)
p.add_argument(
    "--unlock-test",
    required=True,
    help='Must be exactly: CONFIRM',
)
p.add_argument("--all", action="store_true")
p.add_argument("--dataset")
p.add_argument("--representation")
p.add_argument("--ansatz")
p.add_argument("--repeat", type=int)
args = p.parse_args()

if args.unlock_test != "CONFIRM":
    raise SystemExit(
        "Locked TEST remains sealed. Use --unlock-test CONFIRM only after protocol freeze."
    )

cfg = load_config(
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else args.config
)

if not cfg["confirmation"].get("enabled", False):
    raise SystemExit(
        "confirmation.enabled must be true in the confirmation config."
    )

verify_freeze(cfg)

if args.all:
    for d in cfg["datasets"]:
        for rep in enabled_representations(cfg):
            for ansatz in enabled_ansatze(cfg):
                for r in range(int(cfg["sampling"]["n_repeats"])):
                    if is_complete(cfg, d, rep, ansatz, r):
                        print(
                            f"SKIP COMPLETE | {d} | {rep} | {ansatz} | repeat={r}",
                            flush=True,
                        )
                        continue

                    print(
                        f"TEST | {d} | {rep} | {ansatz} | repeat={r}",
                        flush=True,
                    )
                    evaluate_locked_test(
                        cfg, d, rep, ansatz, r
                    )
else:
    if None in (
        args.dataset,
        args.representation,
        args.ansatz,
        args.repeat,
    ):
        p.error(
            "Specify dataset/representation/ansatz/repeat or use --all"
        )

    if is_complete(
        cfg,
        args.dataset,
        args.representation,
        args.ansatz,
        args.repeat,
    ):
        print("Already complete; nothing to do.")
    else:
        evaluate_locked_test(
            cfg,
            args.dataset,
            args.representation,
            args.ansatz,
            args.repeat,
        )
