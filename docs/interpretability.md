# Interpretability: what reaches the four readouts?

The paper's analytical section (Sect. 3, Fig. 4) predicts what each representation can expose to four Z measurements. This page tests those predictions on the **actual locked-test images**, using only the frozen outputs. It is a post hoc, explanatory analysis: nothing is refitted, and no reported endpoint changes.

## Recovering the readouts without the images

Every quantum model computes four expectations $e(x)\in[-1,1]^4$ and then logits $\ell = He + b$. The pipeline saved the softmax probabilities $p = \mathrm{softmax}(\ell)$ for each test image, and $H, b$ in `best_model.pt`. Softmax only removes one additive constant per image, so

$$\log p_c - b_c = (He)_c - k \qquad (c = 1,\dots,C)$$

is a linear system in five unknowns, $e_0..e_3$ and $k$. It has a unique solution whenever $[H, -1]$ has rank 5. That holds for the four tasks with at least five classes: BloodMNIST, TissueMNIST, PathMNIST and OrganAMNIST. Over all 100 runs the largest residual is $3\times10^{-13}$, so the recovered readouts are exact. Code: `analysis/interpretability.py`; reading the checkpoints needs no PyTorch.

For each run we compute two quantities:

* **readout spread:** the standard deviation of each $e_w$ across the 250 test images, averaged over the four readouts. It measures how much the readout changes from image to image.
* **class structure (η²):** the fraction of the total readout variance explained by the class means. It measures how much of that change is about the class.

<p align="center"><img src="../figures/paper/Fig7_readout_diagnostics.png" width="95%" alt="Readout diagnostics"></p>

Mean over the five repetitions (`results/readout_recovered_summary.csv`):

| Task | | PCA16-amp | PCA32-amp | PCA8-angle | QPIE-style | FRQI |
|---|---|---:|---:|---:|---:|---:|
| Blood | spread / η² | 0.30 / 0.47 | 0.25 / 0.53 | 0.19 / 0.47 | 0.08 / 0.65 | 0.04 / 0.80 |
| Tissue | spread / η² | 0.28 / 0.06 | 0.21 / 0.08 | 0.24 / 0.14 | 0.10 / 0.14 | 0.02 / 0.16 |
| **Path** | spread / η² | 0.31 / 0.35 | 0.26 / 0.39 | 0.35 / 0.45 | **0.01 / 0.04** | 0.14 / 0.70 |
| OrganA | spread / η² | 0.32 / 0.40 | 0.23 / 0.42 | 0.20 / 0.44 | 0.17 / 0.65 | 0.09 / 0.67 |

## What this shows

1. **The PathMNIST failure of QPIE-style is a readout failure.** Its four readouts change by about 0.01 across the test images, 20 to 30 times less than in the PCA arms, and almost none of that change relates to the class (η² = 0.04). The linear head therefore produces nearly the same scores for every image. The consensus sends **90% of the test images to a single class** (`results/test_prediction_distribution.csv`), and every one-vs-rest AUC lies between 0.38 and 0.55.
2. **The learning curves show the same thing from the start.** QPIE's validation AUC on PathMNIST stays near 0.5 for the whole run (Supplementary Fig. S6). Four of five selected checkpoints come from epochs 2–17, and their angles stay close to the near-zero initialisation (median RMS angle 0.23, against 0.63–0.80 for QPIE-style on the other five tasks).
3. **FRQI shows that a small readout range can still carry the class.** FRQI's readouts move little (Sect. 3 predicts this: its position readouts start at exactly zero, and the closing CNOT provides a weak signal). Yet they are the most class-structured of all arms on all four tasks. A small range is not the problem; a range unrelated to the class is.
4. **Global brightness is a plausible missing ingredient on PathMNIST.** FRQI separates *adipose* and *background* patches almost perfectly (one-vs-rest AUC 0.99 and 0.98), and PCA8-angle comes close (0.90 and 0.96). QPIE-style is at chance on both (0.45 and 0.55). Both classes are mostly bright. QPIE normalises every image to unit length and so discards global intensity exactly (paper Eq. 6), whereas FRQI stores each pixel's absolute grey level in its colour qubit. The same pattern holds for adipose across all five arms. The three amplitude encodings, which discard the vector norm, separate it poorly (PCA16 0.60, PCA32 0.61, QPIE 0.45). The two encodings that keep magnitudes do not (PCA8-angle 0.90, FRQI 0.99). Within a single coordinate set the contrast is the same: PCA32 logistic regression, which receives the 32 PCA coordinates of PCA32-amplitude without unit-length normalisation, separates adipose at 0.99 against 0.61. Normalisation is not uniformly harmful, though: on normal colon mucosa the normalised encodings reach 0.84–0.85 and PCA32 logistic regression 0.54. This is a mechanistic *hypothesis* consistent with the analysis, not a proven cause. Compression, depth, optimisation and colour removal remain competing explanations; a controlled ablation would separate them.

## Per-class AUC on PathMNIST (locked test, consensus)

| Class | PCA16 | PCA32 | PCA8 | QPIE | FRQI | LR raw | LR PCA32 | RBF-SVM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adipose | 0.60 | 0.61 | 0.90 | 0.45 | 0.99 | 0.99 | 0.99 | 0.97 |
| background | 0.97 | 0.98 | 0.96 | 0.55 | 0.98 | 0.98 | 0.99 | 0.99 |
| debris | 0.51 | 0.45 | 0.70 | 0.49 | 0.64 | 0.64 | 0.63 | 0.75 |
| lymphocytes | 0.53 | 0.57 | 0.61 | 0.50 | 0.54 | 0.55 | 0.50 | 0.64 |
| mucus | 0.67 | 0.69 | 0.56 | 0.51 | 0.76 | 0.75 | 0.73 | 0.57 |
| smooth muscle | 0.60 | 0.58 | 0.81 | 0.54 | 0.70 | 0.69 | 0.72 | 0.79 |
| normal colon mucosa | 0.84 | 0.85 | 0.83 | 0.38 | 0.75 | 0.54 | 0.54 | 0.89 |
| cancer-associated stroma | 0.61 | 0.65 | 0.72 | 0.40 | 0.70 | 0.69 | 0.72 | 0.81 |
| colorectal adenocarcinoma epithelium | 0.75 | 0.77 | 0.77 | 0.48 | 0.65 | 0.74 | 0.70 | 0.83 |

See `results/test_per_class_auc.csv` for all tasks and all eight models.

## Caveats

* The analysis was designed after the test set was opened. It explains an observed failure and does not test a hypothesis that was stated in advance.
* Readouts cannot be recovered for PneumoniaMNIST (2 classes) or OCTMNIST (4 classes), where the system is underdetermined.
* η² summarises linear class structure in four dimensions. A nonlinear head could use structure that η² misses, but the deployed head is linear.
