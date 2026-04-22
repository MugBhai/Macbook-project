#!/usr/bin/env python3
"""
Build MacBook transfer-learning datasets from the real train split and the
matching GT CAD renders converted to GLACE format.
"""

import shutil
from pathlib import Path
from typing import Set


REAL_ROOT = Path("/home/user/Documents/data/GLACE/macbook_A_real/train")
FAKE_ROOT = Path("/home/user/Documents/data/GLACE/macbook_A_gt_renders/train")

OUT_TRAIN = Path("/home/user/Documents/data/GLACE/macbook_A_transfer_train_clean")
OUT_VAL = Path("/home/user/Documents/data/GLACE/macbook_A_transfer_val_clean")

VAL_COUNT = 16


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def make_layout(root: Path) -> None:
    ensure_empty_dir(root)
    for name in ("rgb real", "rgb fake", "poses", "calibration", "depth fake"):
        (root / name).mkdir(parents=True, exist_ok=True)


def fake_name_for_stem(stem: str) -> str:
    return f"query_{stem}"


def evenly_spaced_val_indices(total: int, val_count: int) -> Set[int]:
    if val_count <= 0 or total <= 0:
        return set()
    if val_count >= total:
        return set(range(total))
    return {
        round(i * (total - 1) / (val_count - 1))
        for i in range(val_count)
    }


def copy_pair(stem: str, real_image: Path, out_root: Path) -> None:
    fake_base = fake_name_for_stem(stem)

    shutil.copy2(real_image, out_root / "rgb real" / real_image.name)
    shutil.copy2(FAKE_ROOT / "rgb" / f"{fake_base}.png", out_root / "rgb fake" / f"{stem}.png")
    shutil.copy2(FAKE_ROOT / "poses" / f"{fake_base}.txt", out_root / "poses" / f"{stem}.txt")
    shutil.copy2(FAKE_ROOT / "calibration" / f"{fake_base}.txt", out_root / "calibration" / f"{stem}.txt")
    shutil.copy2(FAKE_ROOT / "depth" / f"{fake_base}.npy", out_root / "depth fake" / f"{stem}.npy")


def summarize(root: Path) -> None:
    print(root.name)
    for name in ("rgb real", "rgb fake", "poses", "calibration", "depth fake"):
        count = len(list((root / name).glob("*")))
        print(f"  {name:12}: {count}")


def main() -> None:
    make_layout(OUT_TRAIN)
    make_layout(OUT_VAL)

    real_images = sorted((REAL_ROOT / "rgb").glob("*"))
    val_indices = evenly_spaced_val_indices(len(real_images), VAL_COUNT)

    train_count = 0
    val_count = 0

    for idx, real_image in enumerate(real_images):
        stem = real_image.stem
        out_root = OUT_VAL if idx in val_indices else OUT_TRAIN
        copy_pair(stem, real_image, out_root)
        if out_root == OUT_VAL:
            val_count += 1
        else:
            train_count += 1

    print(f"Train pairs: {train_count}")
    print(f"Val pairs:   {val_count}")
    summarize(OUT_TRAIN)
    summarize(OUT_VAL)


if __name__ == "__main__":
    main()
