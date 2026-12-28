# ============================================================
# File: scripts/11_make_medmnist_task_figure.py
# Purpose: Create a compact 1x6 figure with one representative
#          thumbnail for each MedMNIST task used in the paper.
# Outputs:
#   - paper_assets/fig_medmnist_tasks_row.pdf
#   - paper_assets/fig_medmnist_tasks_row.png
#   - paper_assets/fig_medmnist_tasks_row_selection.csv
# ============================================================

from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import medmnist
from medmnist import INFO


# ------------------------------------------------------------
# DATASETS USED IN THE PAPER
# ------------------------------------------------------------
DATASETS = [
    {
        "flag": "pneumoniamnist",
        "short_name": "PneumoniaMNIST",
        "modality": "Chest X-ray",
    },
    {
        "flag": "octmnist",
        "short_name": "OCTMNIST",
        "modality": "Retinal OCT B-scan",
    },
    {
        "flag": "bloodmnist",
        "short_name": "BloodMNIST",
        "modality": "Blood cell microscopy",
    },
    {
        "flag": "tissuemnist",
        "short_name": "TissueMNIST",
        "modality": "Kidney tissue tile",
    },
    {
        "flag": "pathmnist",
        "short_name": "PathMNIST",
        "modality": "Pathology tile",
    },
    {
        "flag": "organamnist",
        "short_name": "OrganAMNIST",
        "modality": "Abdominal CT slice",
    },
]


# ------------------------------------------------------------
# OPTIONAL MANUAL OVERRIDE
# If you later find a nicer example for a given dataset,
# set the desired index here. Keep None to use auto-selection.
# These indices refer to the chosen split (default: test).
# ------------------------------------------------------------
MANUAL_SELECTION = {
    "pneumoniamnist": None,
    "octmnist": None,
    "bloodmnist": None,
    "tissuemnist": None,
    "pathmnist": None,
    "organamnist": None,
}


def load_medmnist_dataset(flag, root, split="test", download=True):
    """Load one MedMNIST dataset split."""
    info = INFO[flag]
    py_class = info["python_class"]
    DataClass = getattr(medmnist, py_class)
    ds = DataClass(split=split, root=str(root), download=download, size=28)
    imgs = ds.imgs
    labels = np.asarray(ds.labels).squeeze()
    return ds, imgs, labels


def normalize_for_display(img):
    """Convert image to display-friendly [0,1] array."""
    arr = np.asarray(img).astype(np.float32)

    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    # If stored as uint8, normalize to [0,1]
    if arr.max() > 1.5:
        arr = arr / 255.0

    arr = np.clip(arr, 0.0, 1.0)
    return arr


def representative_score(imgs):
    """
    Score images so we select one that is:
    - relatively close to the dataset average appearance,
    - but not too low-contrast / too bland.
    This gives a stable 'nice' representative example.
    """
    X = imgs.reshape(len(imgs), -1).astype(np.float32)
    if X.max() > 1.5:
        X = X / 255.0

    mean_img = X.mean(axis=0, keepdims=True)
    dist_to_mean = ((X - mean_img) ** 2).mean(axis=1)
    contrast = X.std(axis=1)

    # Standardize
    dist_z = (dist_to_mean - dist_to_mean.mean()) / (dist_to_mean.std() + 1e-8)
    contrast_z = (contrast - contrast.mean()) / (contrast.std() + 1e-8)

    # Prefer closeness to mean, but also some contrast
    score = -dist_z + 0.35 * contrast_z
    return score


def pick_representative_index(flag, imgs):
    """
    Pick one representative image.
    Priority:
      1) MANUAL_SELECTION if given
      2) automatic representative-score selection
    """
    if MANUAL_SELECTION.get(flag) is not None:
        return int(MANUAL_SELECTION[flag])

    scores = representative_score(imgs)
    idx = int(np.argmax(scores))
    return idx


def draw_single_row_figure(selection_records, out_pdf, out_png, dpi=400):
    """
    Create the final compact 1x6 panel figure.
    """
    n = len(selection_records)
    fig, axes = plt.subplots(1, n, figsize=(11.4, 2.2), constrained_layout=True)

    if n == 1:
        axes = [axes]

    for ax, rec in zip(axes, selection_records):
        img = normalize_for_display(rec["image"])

        if img.ndim == 2:
            ax.imshow(img, cmap="gray", interpolation="nearest")
        else:
            ax.imshow(img, interpolation="nearest")

        ax.set_xticks([])
        ax.set_yticks([])

        # Thin border around each thumbnail
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_edgecolor("black")

        # Main label
        ax.set_title(rec["short_name"], fontsize=8.8, fontweight="bold", pad=4)

        # Modality subtitle
        ax.text(
            0.5, -0.12, rec["modality"],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=7.4
        )

    fig.patch.set_facecolor("white")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save_selection_csv(selection_records, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_flag",
            "dataset_name",
            "modality",
            "split",
            "selected_index",
            "label"
        ])
        for rec in selection_records:
            writer.writerow([
                rec["flag"],
                rec["short_name"],
                rec["modality"],
                rec["split"],
                rec["index"],
                rec["label"]
            ])


def main():
    parser = argparse.ArgumentParser(
        description="Generate a compact 1x6 MedMNIST task figure for the paper."
    )
    parser.add_argument(
        "--root",
        type=str,
        default="data/medmnist",
        help="Root folder where MedMNIST data are stored/downloaded."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split from which the representative images are selected."
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="paper_assets",
        help="Output folder for figure files."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download datasets if missing."
    )
    args = parser.parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir)

    selection_records = []

    for meta in DATASETS:
        flag = meta["flag"]
        ds, imgs, labels = load_medmnist_dataset(
            flag=flag,
            root=root,
            split=args.split,
            download=args.download
        )

        idx = pick_representative_index(flag, imgs)
        label = int(labels[idx]) if np.ndim(labels[idx]) == 0 else int(np.asarray(labels[idx]).squeeze())

        selection_records.append({
            "flag": flag,
            "short_name": meta["short_name"],
            "modality": meta["modality"],
            "split": args.split,
            "index": idx,
            "label": label,
            "image": imgs[idx],
        })

    out_pdf = outdir / "fig_medmnist_tasks_row.pdf"
    out_png = outdir / "fig_medmnist_tasks_row.png"
    out_csv = outdir / "fig_medmnist_tasks_row_selection.csv"

    draw_single_row_figure(selection_records, out_pdf, out_png)
    save_selection_csv(selection_records, out_csv)

    print("\nGenerated files:")
    print(f"  PDF : {out_pdf}")
    print(f"  PNG : {out_png}")
    print(f"  CSV : {out_csv}")
    print("\nSelected examples:")
    for rec in selection_records:
        print(
            f"  {rec['flag']:16s} | split={rec['split']:4s} | "
            f"index={rec['index']:4d} | label={rec['label']}"
        )


if __name__ == "__main__":
    main()