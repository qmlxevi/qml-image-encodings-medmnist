import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src"),
)

from qmed.config import load_config
from qmed.classical import run_classical_development


MODELS = [
    "raw784_logreg",
    "raw784_rbf_svm",
    "pca32_logreg",
]


parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    default="configs/primary.yaml",
)

parser.add_argument(
    "--classical-config",
    default="configs/classical.yaml",
)

parser.add_argument(
    "--dataset",
    required=True,
)

parser.add_argument(
    "--repeat",
    type=int,
    required=True,
)

parser.add_argument(
    "--model",
    choices=MODELS,
)

parser.add_argument(
    "--all-models",
    action="store_true",
)

args = parser.parse_args()


cfg_path = (
    ROOT / args.config
    if not Path(args.config).is_absolute()
    else Path(args.config)
)

classical_path = (
    ROOT / args.classical_config
    if not Path(args.classical_config).is_absolute()
    else Path(args.classical_config)
)


cfg = load_config(cfg_path)

with classical_path.open(
    "r",
    encoding="utf-8",
) as f:

    classical_cfg = yaml.safe_load(f)


if args.all_models:

    for model_name in MODELS:

        print(
            f"\n====================================="
            f"\nRUNNING {model_name}"
            f"\n=====================================",
            flush=True,
        )

        run_classical_development(
            cfg,
            classical_cfg,
            args.dataset,
            model_name,
            args.repeat,
        )

else:

    if args.model is None:

        parser.error(
            "Specify --model or use --all-models"
        )

    run_classical_development(
        cfg,
        classical_cfg,
        args.dataset,
        args.model,
        args.repeat,
    )