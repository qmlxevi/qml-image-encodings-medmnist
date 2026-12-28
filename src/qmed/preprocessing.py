from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

EPS = 1e-12

def to_float01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        return x.astype(np.float32) / float(info.max)
    x = x.astype(np.float32)
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    if xmin >= 0.0 and xmax <= 1.0:
        return x
    if xmin >= 0.0 and xmax <= 255.0:
        return x / 255.0
    # Fallback only for unusual MedMNIST-compatible arrays.
    if xmax <= xmin:
        return np.zeros_like(x, dtype=np.float32)
    return (x - xmin) / (xmax - xmin)

def to_grayscale(x: np.ndarray, mode: str = "luminance") -> np.ndarray:
    x = to_float01(x)
    # N,H,W grayscale
    if x.ndim == 3:
        return x
    # N,H,W,3 RGB
    if x.ndim == 4 and x.shape[-1] == 3:
        if mode == "luminance":
            w = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
            return np.tensordot(x, w, axes=([-1], [0])).astype(np.float32)
        if mode == "mean":
            return x.mean(axis=-1, dtype=np.float32)
    raise ValueError(f"Expected N,H,W or N,H,W,3. Got {x.shape}")

def pad_square(images: np.ndarray, target: int = 32) -> np.ndarray:
    if images.ndim != 3 or images.shape[1] != images.shape[2]:
        raise ValueError(f"Expected N,H,H grayscale images, got {images.shape}")
    h = images.shape[1]
    if h > target:
        raise ValueError(f"Cannot pad {h} to smaller target {target}")
    total = target - h
    left = total // 2
    right = total - left
    return np.pad(images, ((0,0),(left,right),(left,right)), mode="constant")

def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    zero = norms[:, 0] < EPS
    norms[zero] = 1.0
    out = x / norms
    if np.any(zero):
        out[zero, 0] = 1.0
    return out.astype(np.float32)

def make_qpie(images_gray: np.ndarray, pad_to: int = 32) -> np.ndarray:
    p = pad_square(images_gray, pad_to)
    flat = p.reshape(len(p), -1)
    return l2_normalize_rows(flat)

def make_frqi(images_gray: np.ndarray, pad_to: int = 32) -> np.ndarray:
    """
    Exact FRQI state vector, with position qubits first and color qubit LAST.

    For each pixel i:
      (cos(theta_i)|0> + sin(theta_i)|1>) / sqrt(N)
    with theta_i = pi/2 * intensity_i.

    Flattening [position, color] makes the color bit the least-significant wire,
    producing [cos(theta_0), sin(theta_0), cos(theta_1), sin(theta_1), ...].
    """
    p = pad_square(images_gray, pad_to)
    flat = p.reshape(len(p), -1).astype(np.float64)
    theta = 0.5 * np.pi * np.clip(flat, 0.0, 1.0)
    n_pix = flat.shape[1]
    states = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    states = states.reshape(len(flat), 2 * n_pix) / np.sqrt(float(n_pix))
    return states.astype(np.float32)

@dataclass
class FittedRepresentation:
    name: str
    kind: str
    n_qubits: int
    pca: PCA | None = None
    scaler: StandardScaler | None = None
    angle_scale: str | None = None

    def transform(self, images_gray: np.ndarray, pad_to: int = 32) -> np.ndarray:
        if self.name == "qpie":
            return make_qpie(images_gray, pad_to)
        if self.name == "frqi":
            return make_frqi(images_gray, pad_to)

        flat = images_gray.reshape(len(images_gray), -1).astype(np.float64)
        z = self.pca.transform(flat)

        if self.kind == "state":
            return l2_normalize_rows(z)
        if self.kind == "angle":
            z = self.scaler.transform(z)
            if self.angle_scale == "tanh_pi_over_3":
                return (np.pi * np.tanh(z / 3.0)).astype(np.float32)
            raise ValueError(f"Unknown angle_scale={self.angle_scale}")
        raise ValueError(self.kind)

def fit_representation(
    name: str,
    train_images_gray: np.ndarray,
    rep_cfg: dict,
    pad_to: int,
    seed: int,
) -> FittedRepresentation:
    if name == "qpie":
        n_qubits = int(round(np.log2(pad_to * pad_to)))
        return FittedRepresentation(name, "state", n_qubits)
    if name == "frqi":
        n_qubits = int(round(np.log2(pad_to * pad_to))) + 1
        return FittedRepresentation(name, "state", n_qubits)

    n_components = int(rep_cfg["pca_components"])
    flat = train_images_gray.reshape(len(train_images_gray), -1).astype(np.float64)
    pca = PCA(n_components=n_components, svd_solver="full", random_state=seed)
    z = pca.fit_transform(flat)
    n_qubits = (
        int(round(np.log2(n_components)))
        if rep_cfg["kind"] == "state"
        else n_components
    )
    scaler = None
    if rep_cfg["kind"] == "angle":
        scaler = StandardScaler().fit(z)

    return FittedRepresentation(
        name=name,
        kind=rep_cfg["kind"],
        n_qubits=n_qubits,
        pca=pca,
        scaler=scaler,
        angle_scale=rep_cfg.get("angle_scale"),
    )

def save_representation(rep: FittedRepresentation, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rep, path)

def load_representation(path: str | Path) -> FittedRepresentation:
    return joblib.load(path)
