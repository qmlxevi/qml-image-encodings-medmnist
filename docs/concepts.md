# Concepts: loading an image into qubits, and what the circuit can see

This page explains, without formalism, the ideas the paper relies on. Equation and figure numbers refer to the article.

## 1. Every quantum classifier starts with a representation

A variational quantum classifier has three parts:

1. **Representation (encoding).** A rule that turns the image into a quantum state $\lvert\psi(x)\rangle$ on $n$ qubits.
2. **Trainable circuit.** A fixed gate pattern with adjustable rotation angles $U(\Theta)$.
3. **Readout.** A few measurements whose averages (expectations) are passed to a small classical layer that outputs class scores.

The representation is the least visible of the three, but it decides which properties of the image are present in the state, and which of those the readout can reach. This study keeps parts 2 and 3 as similar as possible and changes only part 1.

## 2. The five representations

<p align="center"><img src="../figures/paper/Fig2_protocol.png" width="95%" alt="Five pipelines"></p>

| Pipeline | What happens to the 28×28 image | Qubits | Intuition |
|---|---|---:|---|
| **PCA16-amplitude** | Compressed to 16 principal-component scores, which become the 16 amplitudes of a 4-qubit state | 4 | A short summary of the image, stored very compactly; its overall length is discarded |
| **PCA32-amplitude** | Same, with 32 scores | 5 | A slightly longer summary |
| **PCA8-angle** | 8 standardised PCA scores, each sets the rotation angle of its own qubit | 8 | One knob per feature; no entanglement in the loading step |
| **QPIE-style** | All 1024 pixels of the zero-padded 32×32 image become the amplitudes of a 10-qubit state | 10 | The whole image is kept, but only its *pattern*: brightness is normalised away |
| **FRQI** | 10 *position* qubits address the pixels; one *colour* qubit stores each pixel's grey level as an angle | 11 | The whole image is kept, *including* absolute brightness, but it sits in the colour qubit |

Two consequences matter later:

* **Amplitude encodings lose overall scale.** Doubling every pixel gives exactly the same QPIE state (Fig. 4a), so global brightness is invisible to it. For the PCA versions, the discarded norm is the distance from the average training image.
* **FRQI hides intensity from the position qubits.** Before any training, every position-qubit Z measurement gives exactly zero, for every image (Fig. 4b). The image information exists, but only in correlations that a Z measurement does not see.

## 3. One circuit family for all five

<p align="center"><img src="../figures/paper/Fig3_classifier.png" width="95%" alt="Shared variational classifier"></p>

Each layer rotates every qubit ($R_Y$, then $R_Z$) and then entangles neighbours in a fixed ring of CNOT gates $0\to1\to2\cdots\to n{-}1\to0$. A layer on $n$ qubits has $2n$ trainable angles, so wider registers get fewer layers. The depth rule $L=\lfloor 25/n\rfloor$ keeps the circuit budget between 40 and 50 angles:

| | PCA16 | PCA32 | PCA8 | QPIE | FRQI |
|---|---:|---:|---:|---:|---:|
| qubits $n$ | 4 | 5 | 8 | 10 | 11 |
| layers $L$ | 6 | 5 | 3 | 2 | 2 |
| angles $2nL$ | 48 | 50 | 48 | 40 | 44 |
| measured / total wires | 4/4 | 4/5 | 4/8 | 4/10 | 4/11 |

Only the **first four wires** are measured, in every pipeline. They give four numbers $e_0\dots e_3\in[-1,1]$, which a linear layer turns into class scores. For QPIE and FRQI, most of the register is therefore measured only indirectly, through the entangling ring.

## 4. How the ring routes information to the readout

With all angles at zero, one ring turns each measured qubit into a parity of several qubits. Wire 0 becomes the parity of wires $1\dots n{-}1$, and wire $w$ becomes the parity of wires $0\dots w$ (Sect. 2.4). The closing CNOT $n{-}1\to0$ is the only direct path from FRQI's colour qubit to a measured wire. Through it, readout 0 receives a weak, image-dependent signal before training (below 0.021 in magnitude on the 42 example images). Training then has to amplify it. At the deployed depths and with the trained angles, every measured wire depends on every qubit; this is checked exactly in `analysis/verify_ring_routing.py`.

The circuit angles start near zero ($0.05\times$ standard normal). The zero-angle picture above therefore describes where training *begins*.

## 5. What "discrimination" and "consensus" mean here

* **Macro-AUC** is the probability that a randomly chosen image of a class gets a higher score for that class than an image of another class, averaged over classes. A value of 0.5 means chance.
* Five models are trained per pipeline and task, one per development draw. Their predicted probabilities are averaged image by image into one **consensus** prediction, which is scored once on the locked test set.
* **Paired contrasts** compare two pipelines on the same 250 test images, resampled 2,000 times within each class.

## 6. What this benchmark does not show

* No quantum advantage: a classical RBF-SVM on raw pixels is best on every task.
* No clinical utility: the inputs are 28×28 benchmark images, labels are dataset labels, and images are not patients.
* No hardware results: everything is exact, noiseless simulation. The gate counts are logical reference values.
* Encoding is not isolated as a single cause: compression, width, depth and readout fraction change together with the representation. The comparison is between complete pipelines.
