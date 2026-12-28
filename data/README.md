# Data

The MedMNIST v2 images are **not** redistributed. `medmnist==3.0.2` downloads the official 28×28 archives into `data/medmnist/` on first use (`scripts/00_make_manifests.py`). The package checks each archive's MD5 against the values in `medmnist_info.json`.

| File | Size (bytes) | Classes | Official train / val / test | Licence |
|---|---:|---:|---|---|
| pneumoniamnist.npz | 4,170,669 | 2 | 4,708 / 524 / 624 | CC BY 4.0 |
| octmnist.npz | 54,938,180 | 4 | 97,477 / 10,832 / 1,000 | CC BY 4.0 |
| bloodmnist.npz | 35,461,855 | 8 | 11,959 / 1,712 / 3,421 | CC BY 4.0 |
| tissuemnist.npz | 124,962,739 | 8 | 165,466 / 23,640 / 47,280 | CC BY 4.0 |
| pathmnist.npz | 205,615,438 | 9 | 89,996 / 10,004 / 7,180 | CC BY 4.0 |
| organamnist.npz | 38,247,708 | 11 | 34,561 / 6,491 / 17,778 | CC BY 4.0 |

* `medmnist_info.json`: official MedMNIST metadata for the six subsets (class names, split sizes, URLs, MD5), transcribed from `medmnist/info.py` of the MedMNIST code (https://github.com/MedMNIST/MedMNIST, Apache License 2.0).
* `medmnist_sources.bib`: MedMNIST v1 and v2 and the source datasets of all MedMNIST subsets. For the six subsets used here, please cite `medmnistv2` (and, as the MedMNIST authors request, `medmnistv1`), and `octmnist` (PneumoniaMNIST and OCTMNIST), `bloodmnist`, `tissuemnist`, `pathmnist`, `organmnist1` and `organmnist2` (OrganAMNIST).
* Data archive DOI: https://doi.org/10.5281/zenodo.10519652 (the URLs above point to this record).

The experiment uses only the image indices listed in `artifacts/manifests/`, which record the official split and index of every image together with its label. The labels are verified against the archive on load.
