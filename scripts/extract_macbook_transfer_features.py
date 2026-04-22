#!/usr/bin/env python3
"""
Extract real/fake global features for MacBook transfer-learning datasets.

The GLACE feature extractor expects a standard train/rgb layout, so this script
creates temporary layouts for the real and fake sides, runs extraction, and
copies the resulting features.npy files back to the dataset root as
`features real.npy` and `features fake.npy`.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


DEFAULT_GLACE_DATASETS = [
    Path("/home/user/Documents/data/GLACE/macbook_A_transfer_train_clean"),
    Path("/home/user/Documents/data/GLACE/macbook_A_transfer_val_clean"),
]

EXTRACT_SCRIPT = Path("/home/user/glace-3d/datasets/extract_features.py")
CHECKPOINT = Path("/home/user/Downloads/CVPR23_DeitS_Rerank.pth")


def run_extract(images_dir: Path, out_file: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="macbook_transfer_feat_") as tmp_str:
        tmp = Path(tmp_str)
        train_rgb = tmp / "train" / "rgb"
        train_rgb.mkdir(parents=True, exist_ok=True)

        for src in sorted(images_dir.glob("*")):
            shutil.copy2(src, train_rgb / src.name)

        subprocess.run(
            [
                "python3",
                str(EXTRACT_SCRIPT),
                str(tmp),
                "--checkpoint",
                str(CHECKPOINT),
            ],
            check=True,
        )

        shutil.copy2(tmp / "train" / "features.npy", out_file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset_roots",
        nargs="*",
        type=Path,
        help="Optional transfer dataset roots. Defaults to the clean train/val datasets.",
    )
    args = parser.parse_args()

    dataset_roots = args.dataset_roots or DEFAULT_GLACE_DATASETS

    for dataset_root in dataset_roots:
        print(f"\n=== {dataset_root.name} ===")
        run_extract(dataset_root / "rgb real", dataset_root / "features real.npy")
        print("  wrote features real.npy")
        run_extract(dataset_root / "rgb fake", dataset_root / "features fake.npy")
        print("  wrote features fake.npy")


if __name__ == "__main__":
    main()
