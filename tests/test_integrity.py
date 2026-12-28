"""Integrity of the frozen protocol and of the released results (no torch, no MedMNIST download)."""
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

from qmed.config import stable_json_hash, config_public_view, load_config  # noqa: E402
import _common as C  # noqa: E402

FREEZE = json.loads((ROOT / "artifacts" / "protocol_freeze.json").read_text())


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_manifests_unchanged_since_freeze():
    for ds, h in FREEZE["manifest_sha256"].items():
        assert sha256(ROOT / "artifacts" / "manifests" / f"{ds}_manifest.csv") == h


def test_frozen_config_hash():
    cfg = yaml.safe_load((ROOT / "configs" / "diagnostic_min50.yaml").read_text(encoding="utf-8-sig"))
    assert stable_json_hash(cfg) == FREEZE["config_hash"]
    conf = config_public_view(load_config(ROOT / "configs" / "confirmation_frozen.yaml"))
    conf["confirmation"]["enabled"] = False
    assert stable_json_hash(conf) == FREEZE["config_hash"]
    assert FREEZE["training"]["min_epochs"] == 50


def test_manifest_roles_and_sizes():
    for ds in C.DATASETS:
        m = pd.read_csv(ROOT / "artifacts" / "manifests" / f"{ds}_manifest.csv")
        test = m[m.role == "test"]
        assert len(test) == 250 and (test.source_split == "test").all()
        counts = test.label.value_counts()
        assert counts.max() - counts.min() <= 1          # equal per-class counts up to rounding
        for r in range(5):
            assert (m[(m.role == "train") & (m.repeat == r)].source_split == "train").sum() == 500
            assert (m[(m.role == "val") & (m.repeat == r)].source_split == "val").sum() == 250


@pytest.mark.parametrize("ds", C.DATASETS)
def test_quantum_runs_use_frozen_protocol(ds):
    for m in C.QUANTUM:
        for r in range(5):
            meta = json.loads((C.qrun(ds, m, r) / "run_meta.json").read_text())
            assert meta["config_hash"] == FREEZE["config_hash"]
            assert meta["manifest_sha256"] == FREEZE["manifest_sha256"][ds]
            assert meta["test_was_accessed"] is True
            n, L = meta["n_qubits"], meta["layers"]
            assert meta["parameter_counts"]["quantum_trainable"] == 2 * n * L
            assert L == 25 // n
            w = C.load_checkpoint(C.qrun(ds, m, r) / "best_model.pt")["state_dict"]["quantum.weights"]
            assert w.shape == (L, n, 2)


def test_pilot_was_never_tested():
    metas = list((ROOT / "artifacts" / "runs").rglob("run_meta.json"))
    assert len(metas) == 25
    assert not list((ROOT / "artifacts" / "runs").rglob("locked_test_predictions.npz"))
    assert all(json.loads(p.read_text())["test_was_accessed"] is False for p in metas)


def test_results_tables_match_pipeline_summaries():
    cons = pd.read_csv(ROOT / "results" / "test_consensus.csv")
    q = pd.read_csv(ROOT / "artifacts" / "diagnostic_min50" / "_summary_locked_test_consensus.csv")
    q["method"] = q.method.str.replace("__ryrz_ring", "", regex=False)
    c = pd.read_csv(ROOT / "artifacts" / "classical_runs" / "_summary_locked_test_consensus.csv")
    ref = pd.concat([q, c]).merge(cons, on=["dataset", "method"], suffixes=("_ref", ""))
    assert len(ref) == 48
    assert np.allclose(ref.macro_auc, ref.macro_auc_ref, atol=1e-12)
    b = pd.read_csv(ROOT / "artifacts" / "diagnostic_min50" / "_locked_test_paired_bootstrap.csv")
    mine = pd.read_csv(ROOT / "results" / "test_contrasts.csv")
    assert np.allclose(mine.ci95_low, b.ci95_low, atol=1e-12)
    assert np.allclose(mine.ci95_high, b.ci95_high, atol=1e-12)


def test_consensus_recomputes_from_per_image_predictions():
    from collect_results import consensus, consensus_metrics
    cons = pd.read_csv(ROOT / "results" / "test_consensus.csv").set_index(["dataset", "method"])
    for ds in C.DATASETS:
        for m in C.QUANTUM + C.CLASSICAL:
            y, p, s = consensus(ds, m)
            assert abs(consensus_metrics(y, p, s, ds)["macro_auc"] - cons.loc[(ds, m), "macro_auc"]) < 1e-12
