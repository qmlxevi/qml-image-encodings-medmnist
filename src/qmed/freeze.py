from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json

from .config import file_sha256, stable_json_hash, config_public_view

def freeze_protocol(cfg: dict) -> Path:
    out = Path(cfg["project"]["freeze_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_hashes = {}
    for flag in cfg["datasets"]:
        p = Path(cfg["project"]["manifests_root"]) / f"{flag}_manifest.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        manifest_hashes[flag] = file_sha256(p)

    payload = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": stable_json_hash(config_public_view(cfg)),
        "manifest_sha256": manifest_hashes,
        "datasets": cfg["datasets"],
        "representations": {
            k: v for k, v in cfg["representations"].items() if v.get("enabled", False)
        },
        "ansatz": {
            k: v for k, v in cfg["ansatz"].items() if v.get("enabled", False)
        },
        "sampling": cfg["sampling"],
        "training": cfg["training"],
        "confirmation": {
            "bootstrap_reps": cfg["confirmation"]["bootstrap_reps"],
            "equivalence_margin_auc": cfg["confirmation"]["equivalence_margin_auc"],
        },
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return out

def verify_freeze(cfg: dict) -> None:
    path = Path(cfg["project"]["freeze_file"])
    if not path.exists():
        raise RuntimeError("Protocol has not been frozen.")
    frozen = json.loads(path.read_text(encoding="utf-8"))

    # confirmation.enabled itself is intentionally excluded from the frozen hash:
    cfg_copy = config_public_view(cfg)
    cfg_copy = json.loads(json.dumps(cfg_copy))
    cfg_copy["confirmation"]["enabled"] = False

    # Reconstruct frozen-time config by setting enabled=false; this prevents the act
    # of unlocking TEST from changing scientific hyperparameters.
    current_hash = stable_json_hash(cfg_copy)

    # The freeze was normally created while enabled=false.
    if current_hash != frozen["config_hash"]:
        raise RuntimeError(
            "Current config differs from the frozen protocol. Do not unblind TEST. "
            "Restore the frozen scientific configuration or create a new protocol freeze."
        )
    for flag, expected in frozen["manifest_sha256"].items():
        p = Path(cfg["project"]["manifests_root"]) / f"{flag}_manifest.csv"
        if file_sha256(p) != expected:
            raise RuntimeError(f"Manifest changed after freeze: {flag}")
