"""Shared helpers for the analysis scripts.

The analysis layer only *reads* the frozen artifacts in ``artifacts/``; it never
refits a model and never touches the MedMNIST images. It needs numpy, pandas,
scipy, scikit-learn and matplotlib, but not torch or PennyLane.
"""
from __future__ import annotations

import hashlib
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
QRUNS = ART / "diagnostic_min50"          # frozen protocol (min_epochs = 50)
CRUNS = ART / "classical_runs"
PILOT = ART / "runs"                      # Pneumonia pilot, primary.yaml, never tested
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

sys.path.insert(0, str(ROOT / "src"))
from qmed.metrics import compute_metrics  # noqa: E402  (torch-free module)

BASE_SEED = 20270924
N_REPEATS = 5
ANSATZ = "ryrz_ring"

DATASETS = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
DS_SHORT = {"pneumoniamnist": "Pneumonia", "octmnist": "OCT", "bloodmnist": "Blood",
            "tissuemnist": "Tissue", "pathmnist": "Path", "organamnist": "OrganA"}
N_CLASSES = {"pneumoniamnist": 2, "octmnist": 4, "bloodmnist": 8, "tissuemnist": 8,
             "pathmnist": 9, "organamnist": 11}

QUANTUM = ["pca16_amp", "pca32_amp", "pca8_angle", "qpie", "frqi"]
CLASSICAL = ["raw784_logreg", "pca32_logreg", "raw784_rbf_svm"]
LABEL = {"pca16_amp": "PCA16-amp", "pca32_amp": "PCA32-amp", "pca8_angle": "PCA8-angle",
         "qpie": "QPIE-style", "frqi": "FRQI", "raw784_logreg": "LR raw",
         "pca32_logreg": "LR PCA32", "raw784_rbf_svm": "RBF-SVM"}
QUBITS = {"pca16_amp": 4, "pca32_amp": 5, "pca8_angle": 8, "qpie": 10, "frqi": 11}

# The 24 prespecified contrasts (qmed.summary.summarize_locked_test)
CONTRAST_PAIRS = [("qpie", "pca16_amp"), ("frqi", "pca16_amp"),
                  ("qpie", "pca32_amp"), ("frqi", "pca32_amp")]


def derive_seed(base_seed: int, *parts) -> int:
    """Identical to qmed.reproducibility.derive_seed (copied to avoid importing torch)."""
    text = "::".join([str(base_seed), *map(str, parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def qrun(ds: str, method: str, r: int) -> Path:
    return QRUNS / ds / method / ANSATZ / f"repeat_{r:02d}"


def crun(ds: str, method: str, r: int) -> Path:
    return CRUNS / ds / method / f"repeat_{r:02d}"


def run_dir(ds: str, method: str, r: int) -> Path:
    return qrun(ds, method, r) if method in QUANTUM else crun(ds, method, r)


# --------------------------------------------------------------------------
# Torch-free, restricted checkpoint reader (best_model.pt -> numpy arrays)
# --------------------------------------------------------------------------
_DTYPES = {"DoubleStorage": np.float64, "FloatStorage": np.float32, "LongStorage": np.int64}


def load_checkpoint(path: str | Path) -> dict:
    """Read a ``torch.save`` checkpoint written by qmed.training without importing torch.

    Only OrderedDict and plain tensor rebuilds are allowed; any other pickled
    object raises, so the reader cannot execute arbitrary code.
    """
    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split("/")[0]
    order = "little"
    if f"{prefix}/byteorder" in zf.namelist():
        order = zf.read(f"{prefix}/byteorder").decode().strip()

    def rebuild(storage, offset, size, stride, *_):
        n = int(np.prod(size)) if len(size) else 1
        flat = storage[offset: offset + n] if stride in ((), None) or len(size) == 0 else None
        if flat is None:
            arr = np.lib.stride_tricks.as_strided(
                storage[offset:], shape=size,
                strides=[s * storage.itemsize for s in stride]).copy()
            return arr
        return flat.reshape(size).copy()

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                import collections
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if module == "torch" and name in _DTYPES:
                return name
            raise pickle.UnpicklingError(f"blocked: {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            raw = zf.read(f"{prefix}/data/{key}")
            dt = np.dtype(_DTYPES[storage_type]).newbyteorder("<" if order == "little" else ">")
            return np.frombuffer(raw, dtype=dt)

    return _Unpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()


def macro_auc(y, p):
    return compute_metrics(y, p)["macro_auc"]
