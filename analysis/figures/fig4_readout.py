"""Fig. 4 - what the four Z readouts can see, computed exactly on authentic training images.
(a) amplitude normalization removes a global intensity factor; (b) initial readouts for the 42
example images: QPIE-style varies, FRQI is identically zero, and one ordered CNOT ring at zero
angles gives FRQI wire 0 only a weak fine-scale signal; (c) PCA8-angle single-qubit readouts."""
import sys
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyArrowPatch
from style import plt, MM, W2, INK, INK2, MUTED, GRID, FAM, FAM_DARK, save, hairline_grid

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "figures" / "assets" / "samples"
ids = ["pneumoniamnist", "octmnist", "bloodmnist", "tissuemnist", "pathmnist", "organamnist"]
imgs = []
for ds in ids:
    a = np.load(SRC / ds / f"{ds}_examples.npz", allow_pickle=False)
    g = a["grayscale_images"].astype(float)
    imgs += list(g / 255.0 if g.max() > 1.5 else g)
assert len(imgs) == 42

def canvas(x):            # illustration only: image centred on the zero-padded 32x32 canvas
    c = np.zeros((32, 32)); c[2:30, 2:30] = x; return c.ravel()

k = np.arange(1024)
bit = lambda w: (k >> (9 - w)) & 1            # wire 0 = most significant address bit
s_par = (-1) ** np.array([bin(int(kk) & 0b0111111111).count("1") for kk in k])
qpie = np.array([[np.sum((-1) ** bit(w) * canvas(x) ** 2) / np.sum(canvas(x) ** 2) for w in range(4)] for x in imgs])
frqi0 = np.zeros((42, 4))                                         # position-Z before any gate
frqi_ring = np.zeros((42, 4)); frqi_ring[:, 0] = [np.mean(s_par * np.cos(np.pi * canvas(x))) for x in imgs]
print("QPIE range", qpie.min().round(3), qpie.max().round(3), "| FRQI ring Z0 max |.|", np.abs(frqi_ring[:, 0]).max().round(4))

FW, FH = 174.0, 64.0
fig = plt.figure(figsize=(W2, FH * MM))
def ax_mm(x, y, w, h): return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
def label(x, y, letter, text):
    fig.text(x / FW, y / FH, letter, fontsize=9, fontweight="bold", va="top")
    fig.text((x + 3.7) / FW, y / FH, text, fontsize=7.5, fontweight="bold", va="top")

# ---------- a: global intensity is discarded ----------
label(0.5, FH - 0.5, "a", "Amplitude encoding drops global intensity")
x = imgs[0]                                   # PneumoniaMNIST, class 'normal'
t = 15.5
for j, (img, lab) in enumerate([(x, "image x"), (0.5 * x, "0.5 x (darker)")]):
    ax = ax_mm(3.0, 33.5 - j * 25.0, t, t)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(GRID); sp.set_linewidth(0.5); sp.set_visible(True)
    fig.text((3.0 + t / 2) / FW, (33.5 - j * 25.0 - 1.0) / FH, lab, fontsize=6.8, ha="center", va="top")
amp = x / np.linalg.norm(x)
ax = ax_mm(35.0, 20.5, t + 4, t + 4)
ax.imshow(amp, cmap="gray", vmin=0, vmax=amp.max(), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_color(INK2); sp.set_linewidth(0.6); sp.set_visible(True)
fig.text((35.0 + (t + 4) / 2) / FW, 19.3 / FH, "x / ‖x‖₂ = 0.5x / ‖0.5x‖₂\nsame state, same readouts", fontsize=6.8,
         ha="center", va="top", linespacing=1.3)
for y0 in (33.5 + t / 2, 8.5 + t / 2):
    fig.add_artist(FancyArrowPatch(((3.0 + t + 1.0) / FW, y0 / FH), (34.0 / FW, (20.5 + (t + 4) / 2) / FH),
                                   arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.7, transform=fig.transFigure))

# ---------- b: initial readouts on 42 real images ----------
label(62.0, FH - 0.5, "b", "Readouts before training, 42 example images")
ax = ax_mm(70.0, 15.5, 54.0, 40.0)
groups = [(qpie, 0.0, "QPIE-style,\nno circuit"), (frqi0, 5.0, "FRQI,\nno circuit"), (frqi_ring, 10.0, "FRQI after one\nring, zero angles")]
rng = np.random.default_rng(1)
for vals, x0, _ in groups:
    for w in range(4):
        jit = (rng.permutation(42) / 41 - 0.5) * 0.62
        ax.scatter(x0 + w + jit, vals[:, w], s=5.5, color=FAM["native"], edgecolor="white", linewidth=0.3, zorder=3)
ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
ax.set_xlim(-0.7, 13.7); ax.set_ylim(-1.05, 1.05); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_xticks([g[1] + w for g in groups for w in range(4)], ["Z₀", "Z₁", "Z₂", "Z₃"] * 3, fontsize=6.6)
ax.tick_params(axis="x", length=0, pad=2)
ax.set_ylabel("Expectation value")
hairline_grid(ax, "y")
for _, x0, name in groups:
    ax.text(x0 + 1.5, -1.36, name, ha="center", va="top", fontsize=6.6, color=INK, linespacing=1.15,
            transform=ax.transData, clip_on=False)
ax.annotate("0 for every image", (6.5, 0.0), xytext=(6.5, 0.42), ha="center", fontsize=6.4, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.annotate("|Z₀| ≤ 0.021", (10.0, 0.0), xytext=(11.5, -0.42), ha="center", fontsize=6.4, color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))

# ---------- c: PCA8-angle ----------
label(131.0, FH - 0.5, "c", "PCA8-angle, one coordinate")
ax = ax_mm(140.0, 15.5, 31.5, 36.5)
z = np.linspace(-6, 6, 601); th = np.pi * np.tanh(z / 3)
ax.plot(z, np.cos(th), color=FAM["angle"], lw=1.4, zorder=3)
ax.plot(z, np.sin(th), color=INK2, lw=1.0, ls=(0, (3, 1.6)), zorder=2)
zz = 1.8; zc = np.cos(np.pi * np.tanh(zz / 3))
ax.plot([-zz, zz], [zc, zc], color=MUTED, lw=0.6, ls=":", zorder=1)
ax.scatter([-zz, zz], [zc, zc], s=14, color=FAM["angle"], edgecolor="white", linewidth=0.6, zorder=4)
ax.text(2.35, zc, "same ⟨Z⟩", ha="left", va="center", fontsize=6.3, color=INK2)
for i, (lab, col, ls, lw) in enumerate([("⟨Z⟩, measured", FAM["angle"], "-", 1.4), ("⟨X⟩, not measured", INK2, (0, (3, 1.6)), 1.0)]):
    yk = 58.0 - i * 2.9
    fig.add_artist(plt.Line2D([141.0 / FW, 146.0 / FW], [yk / FH] * 2, color=col, lw=lw, ls=ls))
    fig.text(147.2 / FW, yk / FH, lab, fontsize=6.4, va="center")
ax.axhline(0, color=GRID, lw=0.6); ax.axvline(0, color=GRID, lw=0.6)
ax.set_xlim(-6, 6); ax.set_ylim(-1.08, 1.08); ax.set_yticks([-1, 0, 1]); ax.set_xticks([-6, -3, 0, 3, 6])
ax.set_xlabel("Standardized coordinate z", labelpad=2)
ax.set_ylabel("Expectation value", labelpad=1)
save(fig, "Fig4_readout")
