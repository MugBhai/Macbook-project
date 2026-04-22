#!/usr/bin/env python3
"""
Prune obviously broken or extremely weak MacBook transfer samples.

The transfer trainer can destabilize if a paired fake sample has zero usable
coordinates or almost no valid foreground. This script audits valid fake
coordinate support and moves weak samples out of the training split.
"""

from pathlib import Path
from typing import List, Tuple
import shutil

import numpy as np


TRAIN_ROOT = Path("/home/user/Documents/data/GLACE/macbook_A_transfer_train_clean")
DROPPED_ROOT = TRAIN_ROOT / "dropped_low_valid"
VALID_THRESHOLD = 10000


def convert(depth: np.ndarray, pose: np.ndarray, focal: float) -> np.ndarray:
    depth = depth / 1000.0
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx - w / 2
    yy = yy - h / 2

    x3 = xx * depth / focal
    y3 = yy * depth / focal
    eye = np.stack([x3, y3, depth, np.ones_like(depth)], axis=0).reshape(4, -1)

    coords = pose @ eye
    coords = coords.reshape(4, h, w)
    coords[:, depth == 0] = 0
    coords[:, depth > 1000] = 0
    return coords[:3]


def audit_samples() -> List[Tuple[str, int]]:
    rows = []
    for depth_path in sorted((TRAIN_ROOT / "depth fake").glob("*.npy")):
        stem = depth_path.stem
        depth = np.load(depth_path)
        pose = np.loadtxt(TRAIN_ROOT / "poses" / f"{stem}.txt")
        focal = float((TRAIN_ROOT / "calibration" / f"{stem}.txt").read_text().strip())
        coords = convert(depth, pose, focal)
        valid = np.any(coords != 0, axis=0)
        rows.append((stem, int(valid.sum())))
    return sorted(rows, key=lambda x: x[1])


def move_sample(stem: str) -> None:
    DROPPED_ROOT.mkdir(parents=True, exist_ok=True)
    subdirs = {
        "rgb real": f"{stem}.jpg",
        "rgb fake": f"{stem}.png",
        "poses": f"{stem}.txt",
        "calibration": f"{stem}.txt",
        "depth fake": f"{stem}.npy",
    }
    for subdir, filename in subdirs.items():
        src = TRAIN_ROOT / subdir / filename
        dst_dir = DROPPED_ROOT / subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst_dir / filename))


def main() -> None:
    rows = audit_samples()
    to_drop = [stem for stem, valid in rows if valid < VALID_THRESHOLD]

    print("Weakest samples:")
    for stem, valid in rows[:15]:
        print(f"  {stem}: {valid}")

    print(f"\nDropping {len(to_drop)} samples with valid_count < {VALID_THRESHOLD}")
    for stem in to_drop:
        print(f"  dropping {stem}")
        move_sample(stem)

    print("\nRemaining counts:")
    for subdir in ("rgb real", "rgb fake", "poses", "calibration", "depth fake"):
        count = len(list((TRAIN_ROOT / subdir).glob("*")))
        print(f"  {subdir:12}: {count}")


if __name__ == "__main__":
    main()
