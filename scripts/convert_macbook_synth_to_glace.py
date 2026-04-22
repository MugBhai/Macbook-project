"""
Convert synthetic MacBook renders into GLACE format.

This uses the repo's render conversion path directly. Synthetic data stays
train-only for now; we do not need a synthetic test split to train the scene
head or run transfer learning later.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from glace_conversion import GlaceConversion  # noqa: E402


DEFAULT_RENDER_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/database")
DEFAULT_GLACE_OUT = Path("/home/user/Documents/data/GLACE/macbook_A_synth")
TARGET_HEIGHT = 480


def fail_if_output_not_empty(path: Path) -> None:
    if path.exists() and any(path.rglob("*")):
        raise RuntimeError(
            f"Refusing to convert because output is not empty: {path}\n"
            "Move/delete it manually if you really want to reconvert."
        )


def normalize_depth_suffixes(depth_dir: Path) -> int:
    renamed = 0
    for src in sorted(depth_dir.glob("*0001.exr")):
        dst = src.with_name(src.name.replace("0001.exr", ".exr"))
        if dst.exists():
            continue
        shutil.move(str(src), str(dst))
        renamed += 1
    return renamed


def count_files(split_dir: Path, subdir: str) -> int:
    path = split_dir / subdir
    if not path.exists():
        return 0
    return len([p for p in path.iterdir() if p.is_file()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--renders", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_GLACE_OUT)
    args = parser.parse_args()

    render_dir = args.renders
    out_dir = args.out

    if not render_dir.exists():
        raise FileNotFoundError(render_dir)

    fail_if_output_not_empty(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    depth_dir = render_dir / "depth"
    renamed = normalize_depth_suffixes(depth_dir)

    print("=== MacBook synth renders -> GLACE conversion ===")
    print("Renders:", render_dir)
    print("Output:", out_dir)
    if renamed:
        print("Renamed depth files:", renamed)

    GlaceConversion(
        path_to_glace=out_dir,
        num_test=0,
        target_height=TARGET_HEIGHT,
    )._generate_from_renders(
        path_to_renders=render_dir,
        depth_maps=True,
        to_mm=True,
        nn_subsampling=1,
    )

    print("\n=== Final counts ===")
    for split in ["train", "test"]:
        split_dir = out_dir / split
        if not split_dir.exists():
            continue
        print(split)
        for subdir in ["rgb", "calibration", "poses", "depth"]:
            print(f"  {subdir:12}: {count_files(split_dir, subdir)}")


if __name__ == "__main__":
    main()
