"""Fig. 2 - (a) data lanes over the study timeline; (b) the five representation pipelines,
each ending in its qubit register (filled = one of the four measured wires)."""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from style import plt, MM, W2, INK, INK2, MUTED, GRID, FAM, ARM_FAM, ARM_LABEL, save

FW, FH = 174.0, 110.0
Y0 = 6.5  # crop empty bottom margin
fig = plt.figure(figsize=(W2, (FH - Y0) * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(Y0, FH); ax.axis("off")

LIGHT, LIGHT2, SEAL = "#f4f3ef", "#ecebe6", "#d9d8d2"

def box(x, y, w, h, text, fc=LIGHT, ec="none", fs=7, color=INK, weight="normal", ha="center", lw=0.8, pad_x=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 1.8 + pad_x
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, fontweight=weight, linespacing=1.25)

def arrow(p, q, color=INK2, lw=0.8, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=color, lw=lw, shrinkA=0, shrinkB=0))

# ---------------- panel a: protocol lanes ----------------
ax.text(0.5, FH - 0.8, "a", fontsize=9, fontweight="bold", va="top")
ax.text(4.2, FH - 0.8, "Evaluation protocol, applied identically to all six tasks", fontsize=8, fontweight="bold", va="top")
lane_x, lane_w = 0.5, 31.0
dev_x, dev_w = 33.0, 76.0
frz_x, frz_w = 112.0, 15.5
evl_x, evl_w = 130.5, 43.0
lh = 8.6
lanes = [("Official training split", 88.0), ("Official validation split", 78.0), ("Official test split", 68.0)]
for x, w, t in [(dev_x, dev_w, "Development: five paired repetitions, r = 1…5"),
                (frz_x, frz_w, "Freeze"), (evl_x, evl_w, "Locked evaluation, once")]:
    ax.text(x + w / 2, 101.2, t, ha="center", va="center", fontsize=7, color=INK2)
    ax.plot([x, x + w], [98.9, 98.9], color=MUTED, lw=0.6, zorder=0.5)
for name, y in lanes:
    ax.text(lane_x, y + lh / 2, name, va="center", fontsize=7, color=INK)
    ax.plot([lane_x, dev_x + dev_w], [y - 0.8, y - 0.8], color=GRID, lw=0.5, zorder=0.5)
y_tr, y_va, y_te = lanes[0][1], lanes[1][1], lanes[2][1]
box(dev_x, y_tr, dev_w, lh, "TRAIN500, class-balanced: fit PCA, scalers and all models")
box(dev_x, y_va, dev_w, lh, "VAL250, class-balanced: early stopping and model selection")
ax.add_patch(FancyBboxPatch((dev_x, y_te), dev_w, lh, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="white", ec=SEAL, lw=0.8, hatch="////"))
ax.text(dev_x + dev_w / 2, y_te + lh / 2, "TEST250 indices fixed before any fitting, then sealed", ha="center",
        va="center", fontsize=7, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))
span = y_tr + lh - y_te
box(frz_x, y_te, frz_w, span, "Configs and\nmanifests\nhashed\n(SHA-256)", fc=INK, color="white", fs=6.8)
for y in (y_tr, y_va):
    arrow((dev_x + dev_w + 0.4, y + lh / 2), (frz_x - 0.4, y + lh / 2))
ax.add_patch(FancyBboxPatch((evl_x, y_te), evl_w, span, boxstyle="round,pad=0,rounding_size=1.2", fc=LIGHT2, ec="none"))
steps = ["1  Score TEST250 with the frozen\n    150 quantum + 90 classical models",
         "2  Average the five repetitions'\n    scores per test image",
         "3  Macro-AUC and 24 paired\n    bootstrap contrasts"]
for k, t in enumerate(steps):
    ax.text(evl_x + 2.0, y_tr + lh - 1.6 - k * 9.6, t, va="top", fontsize=6.8, color=INK, linespacing=1.2)
arrow((frz_x + frz_w + 0.4, y_te + lh / 2), (evl_x - 0.4, y_te + lh / 2))
ax.text(evl_x + evl_w, y_te - 3.2, "Nothing is refitted once TEST250 is opened", ha="right", va="center", fontsize=6.5, color=INK2)

# ---------------- panel b: pipelines ----------------
top_b = 60.0
ax.text(0.5, top_b, "b", fontsize=9, fontweight="bold", va="top")
ax.text(4.2, top_b, "Representation pipelines: from image to qubit register", fontsize=8, fontweight="bold", va="top")
cols = [(0.5, 26.0, "Pipeline"), (29.0, 24.0, "Input"), (55.0, 30.0, "Classical step"),
        (87.0, 30.0, "Quantum encoding"), (119.0, 41.0, "Register (n qubits)"), (161.0, 12.5, "Layers L")]
hy = top_b - 7.6
for x, w, t in cols:
    ax.text(x if t == "Pipeline" else x + w / 2, hy, t, ha="left" if t == "Pipeline" else "center",
            va="center", fontsize=6.6, color=INK2)
ax.plot([0.5, FW - 0.5], [hy - 2.4, hy - 2.4], color=MUTED, lw=0.6)
rows = [("784 values", "PCA → 16 coefficients", "amplitudes, 2⁴ = 16", 4, 6),
        ("784 values", "PCA → 32 coefficients", "amplitudes, 2⁵ = 32", 5, 5),
        ("784 values", "PCA → 8, standardized", "one $R_Y$ angle per qubit", 8, 3),
        ("32 × 32 padded", "none", "amplitudes, 2¹⁰ = 1024", 10, 2),
        ("32 × 32 padded", "none", "10 position + 1 colour", 11, 2)]
rh, r0 = 7.4, hy - 3.2
for i, (inp, step, enc, n, L) in enumerate(rows):
    yc = r0 - (i + 0.5) * rh
    col = FAM[ARM_FAM[i]]
    ax.add_patch(Rectangle((0.5, yc - 2.6), 1.4, 5.2, fc=col, ec="none"))
    ax.text(3.0, yc, ARM_LABEL[i], va="center", fontsize=7, fontweight="bold")
    box(29.0, yc - 2.7, 24.0, 5.4, inp, fs=6.8)
    box(55.0, yc - 2.7, 30.0, 5.4, step, fs=6.8, color=INK if step != "none" else MUTED,
        fc=LIGHT if step != "none" else "white", ec="none" if step != "none" else GRID)
    box(87.0, yc - 2.7, 30.0, 5.4, enc, fs=6.8, fc="white", ec=col, lw=0.9)
    for p, q in [(53.0, 55.0), (85.0, 87.0), (117.0, 119.0)]:
        arrow((p + 0.2, yc), (q - 0.2, yc), lw=0.6)
    pitch, rr = 3.65, 1.25
    for k in range(n):
        cx = 120.6 + k * pitch
        measured = k < 4
        is_colour = (i == 4 and k == n - 1)
        if is_colour:
            ax.add_patch(Rectangle((cx - rr, yc - rr), 2 * rr, 2 * rr, fc="white", ec=col, lw=0.9))
        else:
            ax.add_patch(Circle((cx, yc), rr, fc=col if measured else "white", ec=col, lw=0.9))
    ax.text(161.0 + 6.25, yc, f"{L}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    if i < 4:
        ax.plot([0.5, FW - 0.5], [yc - rh / 2, yc - rh / 2], color=GRID, lw=0.5)
# legend for register glyphs
ly = r0 - 5 * rh - 3.6
ax.add_patch(Circle((88.6, ly), 1.25, fc=MUTED, ec=MUTED, lw=0.9)); ax.text(90.8, ly, "measured (Z on q₀–q₃)", va="center", fontsize=6.5, color=INK2)
ax.add_patch(Circle((120.6, ly), 1.25, fc="white", ec=MUTED, lw=0.9)); ax.text(122.8, ly, "not measured", va="center", fontsize=6.5, color=INK2)
ax.add_patch(Rectangle((143.6 - 1.25, ly - 1.25), 2.5, 2.5, fc="white", ec=MUTED, lw=0.9))
ax.text(145.8, ly, "FRQI colour qubit (q₁₀)", va="center", fontsize=6.5, color=INK2)
ax.text(0.5, ly, "Depth L = ⌊25/n⌋ keeps 2nL = 40–50 trainable angles (Fig. 3).", va="center", fontsize=6.5, color=INK2)
save(fig, "Fig2_protocol")
