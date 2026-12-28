"""Provenance checks beyond tests/test_integrity.py (no torch, no MedMNIST download).

* every one of the 90 classical runs carries the frozen manifests, the frozen quantum base
  configuration and the hash of configs/classical.yaml;
* every manifest seed and per-class quota follows the documented derivation;
* every quantum run's initialisation seed is the documented, representation-paired seed;
* the PneumoniaMNIST pilot and the final rule differ only where the pilot stopped early;
* a helpful message if Git rewrote the line endings of the byte-exact frozen files.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import _common as C  # noqa: E402
from qmed.config import stable_json_hash  # noqa: E402

FREEZE = json.loads((ROOT / "artifacts" / "protocol_freeze.json").read_text())
CLASSICAL_HASH = stable_json_hash(
    yaml.safe_load((ROOT / "configs" / "classical.yaml").read_text(encoding="utf-8-sig")))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_line_endings_of_frozen_manifests_were_not_rewritten():
    """The freeze hashes cover the exact bytes (CRLF). Git must not normalise them (.gitattributes)."""
    for ds, h in FREEZE["manifest_sha256"].items():
        raw = (ROOT / "artifacts" / "manifests" / f"{ds}_manifest.csv").read_bytes()
        if _sha(raw) == h:
            continue
        crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if _sha(crlf) == h:
            pytest.fail(
                f"{ds}_manifest.csv lost its CRLF line endings: Git converted them (core.autocrlf). The "
                "content is unchanged but the bytes no longer match the freeze hash. Make sure "
                ".gitattributes ('* -text') is in the repository, copy the original files back (from the "
                "release archive) and commit them again; then re-clone.")
        pytest.fail(f"{ds}_manifest.csv differs from the frozen manifest (content changed)")


@pytest.mark.parametrize("ds", C.DATASETS)
def test_classical_runs_use_frozen_inputs(ds):
    for m in C.CLASSICAL:
        for r in range(C.N_REPEATS):
            d = C.crun(ds, m, r)
            meta = json.loads((d / "run_meta.json").read_text())
            assert meta["manifest_sha256"] == FREEZE["manifest_sha256"][ds]
            assert meta["quantum_base_config_hash"] == FREEZE["config_hash"]
            assert meta["classical_config_hash"] == CLASSICAL_HASH
            assert meta["scaler_fitted_on"] == "TRAIN_ONLY"
            assert meta["n_train"] == 500 and meta["n_val"] == 250
            assert meta["test_was_accessed"] is True
            assert (d / "locked_test_predictions.npz").exists()


@pytest.mark.parametrize("ds", C.DATASETS)
def test_manifest_seeds_and_quotas_follow_the_documented_rule(ds):
    m = pd.read_csv(ROOT / "artifacts" / "manifests" / f"{ds}_manifest.csv")
    n_cls = C.N_CLASSES[ds]

    def quotas(n):
        return [n // n_cls + (i < n % n_cls) for i in range(n_cls)]

    test = m[m.role == "test"]
    assert set(test.sampling_seed) == {C.derive_seed(C.BASE_SEED, ds, "LOCKED_TEST")}
    assert test.label.value_counts().sort_index().tolist() == quotas(250)
    assert not test.source_index.duplicated().any()
    for r in range(C.N_REPEATS):
        for role, n in (("train", 500), ("val", 250)):
            sub = m[(m.role == role) & (m.repeat == r)]
            assert set(sub.sampling_seed) == {C.derive_seed(C.BASE_SEED, ds, role, r)}
            assert sub.label.value_counts().sort_index().tolist() == quotas(n)
            assert not sub.source_index.duplicated().any()


@pytest.mark.parametrize("ds", C.DATASETS)
def test_initialisation_seed_is_paired_across_representations(ds):
    for r in range(C.N_REPEATS):
        expected = C.derive_seed(C.BASE_SEED, ds, C.ANSATZ, r, "model_init")
        for m in C.QUANTUM:
            assert json.loads((C.qrun(ds, m, r) / "run_meta.json").read_text())["seed"] == expected


def test_pilot_and_final_rule_differ_only_where_the_pilot_stopped_before_epoch_50():
    """Same seeds: the 50-epoch minimum can only matter for pilot runs that stopped before epoch 50."""
    same, changed = [], []
    for m in C.QUANTUM:
        for r in range(C.N_REPEATS):
            a = C.PILOT / "pneumoniamnist" / m / C.ANSATZ / f"repeat_{r:02d}"
            b = C.qrun("pneumoniamnist", m, r)
            ha, hb = pd.read_csv(a / "history.csv"), pd.read_csv(b / "history.csv")
            k = min(len(ha), len(hb))
            assert np.allclose(ha.val_macro_auc[:k], hb.val_macro_auc[:k], atol=1e-12)  # identical trajectories
            pa, pb = np.load(a / "val_predictions.npz")["probs"], np.load(b / "val_predictions.npz")["probs"]
            (same if np.array_equal(pa, pb) else changed).append((m, r, len(ha)))
    assert len(same) == 22
    assert sorted((m, r) for m, r, _ in changed) == [("frqi", 4), ("pca8_angle", 0), ("qpie", 2)]
    assert all(epochs < 50 for _, _, epochs in changed)
