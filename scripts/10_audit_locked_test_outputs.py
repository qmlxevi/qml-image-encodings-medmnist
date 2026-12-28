import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.experiment import (
    enabled_representations,
    enabled_ansatze,
)
from qmed.classical import classical_run_dir
from qmed.classical_confirmation import CLASSICAL_MODELS

cfg = load_config(ROOT / "configs/confirmation_frozen.yaml")

q_expected = (
    len(cfg["datasets"])
    * len(enabled_representations(cfg))
    * len(enabled_ansatze(cfg))
    * int(cfg["sampling"]["n_repeats"])
)

q_complete = 0
q_false = 0

for d in cfg["datasets"]:
    for rep in enabled_representations(cfg):
        for ansatz in enabled_ansatze(cfg):
            for r in range(int(cfg["sampling"]["n_repeats"])):
                out = (
                    Path(cfg["project"]["runs_root"])
                    / d
                    / rep
                    / ansatz
                    / f"repeat_{r:02d}"
                )
                pred = out / "locked_test_predictions.npz"
                met = out / "locked_test_metrics.json"
                meta = out / "run_meta.json"

                if pred.exists() and met.exists() and meta.exists():
                    with meta.open("r", encoding="utf-8") as f:
                        m = json.load(f)
                    if m.get("test_was_accessed", False):
                        q_complete += 1
                    else:
                        q_false += 1

c_expected = (
    len(cfg["datasets"])
    * len(CLASSICAL_MODELS)
    * int(cfg["sampling"]["n_repeats"])
)

c_complete = 0
c_false = 0

for d in cfg["datasets"]:
    for model_name in CLASSICAL_MODELS:
        for r in range(int(cfg["sampling"]["n_repeats"])):
            out = classical_run_dir(
                cfg, d, model_name, r
            )
            pred = out / "locked_test_predictions.npz"
            met = out / "locked_test_metrics.json"
            meta = out / "run_meta.json"

            if pred.exists() and met.exists() and meta.exists():
                with meta.open("r", encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("test_was_accessed", False):
                    c_complete += 1
                else:
                    c_false += 1

print("\n===== LOCKED TEST AUDIT =====")
print(
    f"Quantum complete:   {q_complete}/{q_expected}"
)
print(
    f"Classical complete: {c_complete}/{c_expected}"
)
print(
    f"Quantum artifacts with TEST flag still false:   {q_false}"
)
print(
    f"Classical artifacts with TEST flag still false: {c_false}"
)
