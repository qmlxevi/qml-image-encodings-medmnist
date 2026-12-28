from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import medmnist
from medmnist import INFO

from .reproducibility import derive_seed

def load_official_split(flag: str, split: str, root: str | Path, download: bool = True):
    # MedMNIST requires the root directory to exist before dataset construction.
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    info = INFO[flag]
    klass = getattr(medmnist, info["python_class"])
    ds = klass(split=split, root=str(root), download=download, size=28)

    x = np.asarray(ds.imgs)
    y = np.asarray(ds.labels).reshape(-1).astype(int)

    return x, y, info

def class_quotas(y: np.ndarray, n: int) -> dict[int, int]:
    classes = sorted(np.unique(y).tolist())
    base = n // len(classes)
    rem = n % len(classes)
    # The remainder is distributed deterministically by sorted class id.
    return {c: base + (i < rem) for i, c in enumerate(classes)}

def balanced_indices(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    quotas = class_quotas(y, n)
    rng = np.random.default_rng(seed)
    chosen = []
    for c, q in quotas.items():
        idx = np.flatnonzero(y == c)
        if len(idx) < q:
            raise ValueError(
                f"Class {c} contains {len(idx)} samples but balanced sampling requires {q}."
            )
        chosen.append(rng.choice(idx, size=q, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out.astype(int)

def stratified_indices(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Proportional stratified sample with exact total n."""
    from sklearn.model_selection import train_test_split
    all_idx = np.arange(len(y))
    chosen, _ = train_test_split(
        all_idx,
        train_size=n,
        stratify=y,
        random_state=seed,
    )
    return np.asarray(chosen, dtype=int)

def sample_indices(y, n, seed, balanced=True):
    return balanced_indices(y, n, seed) if balanced else stratified_indices(y, n, seed)

def build_manifests(cfg: dict, download: bool = True) -> list[Path]:
    root = Path(cfg["project"]["data_root"])
    out_root = Path(cfg["project"]["manifests_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    base_seed = int(cfg["project"]["seed"])
    s_cfg = cfg["sampling"]
    balanced = bool(s_cfg["balanced"])
    paths = []

    for flag in cfg["datasets"]:
        records = []

        # Locked TEST: sampled ONCE from the official MedMNIST test partition.
        _, y_test, _ = load_official_split(flag, "test", root, download=download)
        test_seed = derive_seed(base_seed, flag, "LOCKED_TEST")
        test_idx = sample_indices(y_test, int(s_cfg["n_test"]), test_seed, balanced)
        for idx in test_idx:
            records.append({
                "dataset": flag, "role": "test", "repeat": -1,
                "source_split": "test", "source_index": int(idx),
                "label": int(y_test[idx]), "sampling_seed": int(test_seed),
            })

        # Repeated development TRAIN/VAL subsets.
        _, y_train, _ = load_official_split(flag, "train", root, download=download)
        _, y_val, _ = load_official_split(flag, "val", root, download=download)

        for r in range(int(s_cfg["n_repeats"])):
            train_seed = derive_seed(base_seed, flag, "train", r)
            val_seed = derive_seed(base_seed, flag, "val", r)
            tr_idx = sample_indices(y_train, int(s_cfg["n_train"]), train_seed, balanced)
            va_idx = sample_indices(y_val, int(s_cfg["n_val"]), val_seed, balanced)

            for idx in tr_idx:
                records.append({
                    "dataset": flag, "role": "train", "repeat": r,
                    "source_split": "train", "source_index": int(idx),
                    "label": int(y_train[idx]), "sampling_seed": int(train_seed),
                })
            for idx in va_idx:
                records.append({
                    "dataset": flag, "role": "val", "repeat": r,
                    "source_split": "val", "source_index": int(idx),
                    "label": int(y_val[idx]), "sampling_seed": int(val_seed),
                })

        df = pd.DataFrame(records)
        path = out_root / f"{flag}_manifest.csv"
        df.to_csv(path, index=False)
        paths.append(path)

    return paths

def load_role_from_manifest(cfg: dict, flag: str, role: str, repeat: int | None):
    mpath = Path(cfg["project"]["manifests_root"]) / f"{flag}_manifest.csv"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing manifest: {mpath}. Run scripts/00_make_manifests.py first.")
    df = pd.read_csv(mpath)

    if role == "test":
        sub = df[df.role == "test"].copy()
    else:
        if repeat is None:
            raise ValueError("repeat is required for train/val")
        sub = df[(df.role == role) & (df.repeat == repeat)].copy()

    if sub.empty:
        raise ValueError(f"No rows for {flag=} {role=} {repeat=}")

    source_split = sub["source_split"].iloc[0]
    x, y, info = load_official_split(
        flag, source_split, cfg["project"]["data_root"], download=True
    )
    idx = sub["source_index"].to_numpy(dtype=int)
    x_sel = x[idx]
    y_sel = y[idx]

    # Defensive lock: labels stored in the manifest must match source data.
    if not np.array_equal(y_sel.astype(int), sub["label"].to_numpy(dtype=int)):
        raise RuntimeError(f"Manifest label mismatch for {flag}/{role}/repeat={repeat}")
    return x_sel, y_sel.astype(int), info, sub
