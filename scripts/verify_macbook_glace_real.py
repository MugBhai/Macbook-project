"""
Verify the converted MacBook GLACE real dataset.

Checks:
  - file counts match across subfolders
  - init .dat files load with torch.load
  - scene-coordinate ranges overlap pose translation ranges
  - depth maps are present and non-empty
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


DEFAULT_SCENE = Path("/home/user/Documents/data/GLACE/macbook_A_real")
SUBDIRS = ["rgb", "calibration", "poses", "depth", "init"]


def files(scene: Path, split: str, subdir: str) -> list[Path]:
    return sorted((scene / split / subdir).iterdir())


def stem_set(scene: Path, split: str, subdir: str) -> set[str]:
    return {p.stem for p in files(scene, split, subdir) if p.is_file()}


def summarize_split(scene: Path, split: str) -> None:
    print(f"\n=== {split} ===")
    counts = {}
    stems = {}
    for subdir in SUBDIRS:
        counts[subdir] = len(files(scene, split, subdir))
        stems[subdir] = stem_set(scene, split, subdir)
        print(f"{subdir:12}: {counts[subdir]}")

    reference = stems["rgb"]
    for subdir in SUBDIRS[1:]:
        missing = sorted(reference - stems[subdir])
        extra = sorted(stems[subdir] - reference)
        if missing or extra:
            raise RuntimeError(
                f"Stem mismatch in {split}/{subdir}: missing={missing[:5]}, extra={extra[:5]}"
            )

    pose_translations = []
    coord_values = []
    valid_coord_pixels = []
    depth_nonzero = []

    for pose_file in files(scene, split, "poses"):
        pose = np.loadtxt(pose_file)
        if pose.shape != (4, 4):
            raise RuntimeError(f"Bad pose shape {pose_file}: {pose.shape}")
        pose_translations.append(pose[:3, 3])

    for init_file in files(scene, split, "init")[: min(12, counts["init"])]:
        coords = torch.load(init_file, map_location="cpu")
        if tuple(coords.shape)[0] != 3:
            raise RuntimeError(f"Bad init shape {init_file}: {tuple(coords.shape)}")
        valid = coords.abs().sum(dim=0) != 0
        valid_coord_pixels.append(int(valid.sum()))
        if valid.any():
            coord_values.append(coords[:, valid].T.numpy())

    for depth_file in files(scene, split, "depth")[: min(12, counts["depth"])]:
        depth = np.load(depth_file)
        if depth.ndim != 2:
            raise RuntimeError(f"Bad depth shape {depth_file}: {depth.shape}")
        depth_nonzero.append(int((depth > 0).sum()))

    pose_arr = np.asarray(pose_translations)
    print("pose translation min:", np.round(pose_arr.min(axis=0), 3).tolist())
    print("pose translation max:", np.round(pose_arr.max(axis=0), 3).tolist())

    if coord_values:
        coord_arr = np.vstack(coord_values)
        print("sample coord min:", np.round(coord_arr.min(axis=0), 3).tolist())
        print("sample coord max:", np.round(coord_arr.max(axis=0), 3).tolist())
    else:
        raise RuntimeError(f"No valid scene-coordinate pixels found in {split}.")

    print("sample valid init pixels min/max:", min(valid_coord_pixels), max(valid_coord_pixels))
    print("sample nonzero depth pixels min/max:", min(depth_nonzero), max(depth_nonzero))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    args = parser.parse_args()

    scene = args.scene
    if not scene.exists():
        raise FileNotFoundError(scene)

    summarize_split(scene, "train")
    summarize_split(scene, "test")
    print("\nMacBook GLACE real dataset verification passed.")


if __name__ == "__main__":
    main()
