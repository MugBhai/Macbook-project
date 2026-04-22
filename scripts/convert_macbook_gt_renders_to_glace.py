#!/usr/bin/env python3
"""
Convert MacBook GT CAD renders to GLACE format.

This creates a synthetic-style GLACE dataset from the aligned GT renders so the
files can be reused for transfer learning.
"""

from pathlib import Path
import shutil
import sys


REPO_SRC = Path("/home/user/3d-localization/src")
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from glace_conversion import GlaceConversion  # noqa: E402


RENDERS = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/renders")
OUT = Path("/home/user/Documents/data/GLACE/macbook_A_gt_renders")


def rename_depth_suffixes(depth_dir: Path) -> int:
    renamed = 0
    for path in sorted(depth_dir.glob("*0001.exr")):
        target = path.with_name(path.name.replace("0001.exr", ".exr"))
        if not target.exists():
            path.rename(target)
            renamed += 1
    return renamed


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_empty_dir(OUT)

    renamed = rename_depth_suffixes(RENDERS / "depth")
    print(f"Renamed {renamed} depth files.")

    GlaceConversion(
        path_to_glace=OUT,
        num_test=0,
        target_height=480,
    )._generate_from_renders(
        path_to_renders=RENDERS,
        depth_maps=True,
        to_mm=True,
        nn_subsampling=1,
    )

    for split in ("train", "test"):
        split_dir = OUT / split
        if not split_dir.exists():
            continue
        print(split)
        for subdir in ("rgb", "calibration", "poses", "depth"):
            count = len(list((split_dir / subdir).glob("*")))
            print(f"  {subdir:12}: {count}")


if __name__ == "__main__":
    main()
