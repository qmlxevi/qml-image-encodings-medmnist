"""Fig. 1 - every class of every task, at native 28x28 resolution, plus the luminance input
that all models receive for the two RGB tasks. Authentic MedMNIST training images only."""
import sys
from pathlib import Path
import numpy as np
from style import plt, MM, W2, INK, INK2, MUTED, GRID, save

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "figures" / "assets" / "samples"
ids = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
title = ["PneumoniaMNIST", "OCTMNIST", "BloodMNIST", "TissueMNIST", "PathMNIST", "OrganAMNIST"]
modality = ["Pediatric chest X-ray", "Retinal OCT", "Blood-cell microscopy",
            "Kidney-cortex microscopy", "Colorectal H&E histology", "Abdominal CT"]
names = [["Normal", "Pneumonia"],
         ["CNV", "DME", "Drusen", "Normal"],
         ["Basophil", "Eosinophil", "Erythro-\nblast", "Immature\ngranulo.", "Lympho-\ncyte", "Monocyte",
          "Neutrophil", "Platelet"],
         ["Coll. duct/\nconn. tub.", "Distal\nconv. tub.", "Glomerular\nendoth.", "Interstit.\nendoth.",
          "Leuko-\ncytes", "Podocytes", "Proximal\ntubule", "Thick asc.\nlimb"],
         ["Adipose", "Back-\nground", "Debris", "Lympho-\ncytes", "Mucus", "Smooth\nmuscle", "Normal\nmucosa",
          "Cancer\nstroma", "Adenocarc.\nepithelium"],
         ["Bladder", "Femur L", "Femur R", "Heart", "Kidney L", "Kidney R", "Liver", "Lung L", "Lung R",
          "Pancreas", "Spleen"]]
lum_pick = {"bloodmnist": 0, "pathmnist": 8}   # class shown again as luminance input

H = 128 * MM
fig = plt.figure(figsize=(W2, H))
FW, FH = 174.0, 128.0
def ax_mm(x, y, w, h):  # x,y = lower-left in mm
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

left_col, x0, pitch, thumb = 0.0, 36.0, 11.25, 10.2
lum_x = 174.0 - thumb - 0.4
row_h, top = 20.4, 121.5
fig.text(x0 / FW, (top + 2.2) / FH, "Training examples, one per class (native colour, 28 × 28 pixels)",
         fontsize=7, color=INK2, va="bottom")
fig.text(173.8 / FW, (top + 2.2) / FH, "Model input", fontsize=7, color=INK2,
         va="bottom", ha="right")

for r, ds in enumerate(ids):
    a = np.load(SRC / ds / f"{ds}_examples.npz", allow_pickle=False)
    imgs, gray, labels = a["native_images"], a["grayscale_images"], a["labels"]
    assert list(labels) == list(range(len(names[r])))
    y_img = top - r * row_h - thumb
    # row label block
    fig.text(0.5 / FW, (y_img + thumb) / FH, f"{chr(97 + r)}", fontsize=9, fontweight="bold", va="top")
    fig.text(4.2 / FW, (y_img + thumb) / FH, title[r], fontsize=8, fontweight="bold", va="top")
    fig.text(4.2 / FW, (y_img + thumb - 4.0) / FH, modality[r], fontsize=7, color=INK2, va="top")
    fig.text(4.2 / FW, (y_img + thumb - 7.4) / FH, f"{len(names[r])} classes", fontsize=7, color=INK2, va="top")
    for c, im in enumerate(imgs):
        ax = ax_mm(x0 + c * pitch, y_img, thumb, thumb)
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GRID); s.set_linewidth(0.5)
        fig.text((x0 + c * pitch + thumb / 2) / FW, (y_img - 0.9) / FH, names[r][c], fontsize=6.3,
                 color=INK, ha="center", va="top", linespacing=1.05)
    if ds in lum_pick:
        k = lum_pick[ds]
        ax = ax_mm(lum_x, y_img, thumb, thumb)
        ax.imshow(gray[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(INK2); s.set_linewidth(0.6)
        short = names[r][k].replace("\n", " ").replace("- ", "")
        fig.text((lum_x + thumb / 2) / FW, (y_img - 0.9) / FH, f"{short.split()[0]},\nluminance",
                 fontsize=6.3, color=INK, ha="center", va="top", linespacing=1.05)
        # mark the source thumbnail and connect the end of the strip to its luminance copy
        src = ax_mm(x0 + k * pitch - 0.35, y_img - 0.35, thumb + 0.7, thumb + 0.7)
        src.set_xticks([]); src.set_yticks([]); src.patch.set_alpha(0)
        for s_ in src.spines.values():
            s_.set_visible(True); s_.set_color(INK); s_.set_linewidth(0.9)
        xs = x0 + (len(imgs) - 1) * pitch + thumb
        fig.add_artist(plt.Line2D([(xs + 1.0) / FW, (lum_x - 1.0) / FW],
                                  [(y_img + thumb / 2) / FH] * 2, color=MUTED, lw=0.6, ls=(0, (2, 1.5))))
    # row separator
    if r < 5:
        yy = y_img - 7.6
        fig.add_artist(plt.Line2D([0.5 / FW, 173.5 / FW], [yy / FH] * 2, color=GRID, lw=0.5))

fig.text(0.5 / FW, 0.6 / FH, "CNV, choroidal neovascularization; DME, diabetic macular edema. "
         "All models use Rec. 709 luminance; for grayscale tasks the input equals the image shown.",
         fontsize=6.3, color=INK2, va="bottom")
save(fig, "Fig1_tasks")
