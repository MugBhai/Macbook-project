"""
Convert the MacBook real COLMAP reconstruction into GLACE format.

Safety choices:
  - Refuses to run if the output folder already contains files.
  - Performs ONE clean conversion pass with scene_coordinates=True.
  - Converts all registered images first, then moves 20 evenly spaced samples
    into test/ so the test split is not just the first chronological segment.
  - Filters scene coordinates to an object-centric CAD bounding box so the
    dataset focuses on the MacBook instead of the cardboard / floor / room.
  - Treats the MacBook CAD scene units as centimeters. Depth is first written
    in CAD units (cm) and then converted to GLACE's expected millimeters.

Output:
  /home/user/Documents/data/GLACE/macbook_A_real/
    train/{rgb,calibration,poses,depth,init}
    test/{rgb,calibration,poses,depth,init}
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from glace_conversion import GlaceConversion  # noqa: E402


DEFAULT_GLACE_OUT = Path("/home/user/Documents/data/GLACE/macbook_A_real")
DEFAULT_NVM_FILE = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/reconstruction.nvm")
DEFAULT_IMAGE_DIR = Path("/home/user/Documents/data/models/MacBook/Reference/dense/images")
DEFAULT_T_SFM_CAD = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")

TARGET_HEIGHT = 480
NUM_TEST = 20
SUBDIRS = ["rgb", "calibration", "poses", "depth", "init"]

# CAD bounding box measured from the imported MacBook blend.
CAD_MIN = np.array([-15.1828, -10.7588, -0.7456], dtype=np.float32)
CAD_MAX = np.array([15.1817, 18.3977, 19.7322], dtype=np.float32)
BBOX_MARGIN_CM = np.array([10.0, 10.0, 10.0], dtype=np.float32)


def fail_if_output_not_empty(path: Path) -> None:
    if path.exists() and any(path.rglob("*")):
        raise RuntimeError(
            f"Refusing to convert because output is not empty: {path}\n"
            "Move/delete it manually if you really want to reconvert."
        )


def choose_even_test_stems(train_rgb: Path, count: int) -> list[str]:
    names = sorted(p.name for p in train_rgb.iterdir() if p.is_file())
    if len(names) < count:
        raise RuntimeError(f"Need at least {count} images, found {len(names)}.")
    if count == 0:
        return []
    indices = np.linspace(0, len(names) - 1, count).round().astype(int)
    stems = [Path(names[i]).stem for i in indices]
    return stems


def move_one_stem_to_test(stem: str) -> None:
    # RGB keeps the original image extension.
    rgb_matches = list((GLACE_OUT / "train" / "rgb").glob(stem + ".*"))
    if len(rgb_matches) != 1:
        raise RuntimeError(f"Expected one RGB file for {stem}, found {rgb_matches}")

    moves = [(rgb_matches[0], GLACE_OUT / "test" / "rgb" / rgb_matches[0].name)]
    moves += [
        (GLACE_OUT / "train" / "calibration" / f"{stem}.txt", GLACE_OUT / "test" / "calibration" / f"{stem}.txt"),
        (GLACE_OUT / "train" / "poses" / f"{stem}.txt", GLACE_OUT / "test" / "poses" / f"{stem}.txt"),
        (GLACE_OUT / "train" / "depth" / f"{stem}.npy", GLACE_OUT / "test" / "depth" / f"{stem}.npy"),
        (GLACE_OUT / "train" / "init" / f"{stem}.dat", GLACE_OUT / "test" / "init" / f"{stem}.dat"),
    ]

    for src, dst in moves:
        if not src.exists():
            raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))


def count_files(split: str, subdir: str) -> int:
    path = GLACE_OUT / split / subdir
    return len([p for p in path.iterdir() if p.is_file()]) if path.exists() else 0


def filter_object_centric_targets(split: str) -> None:
    """
    Keep only scene-coordinate pixels that fall within a padded CAD-space box
    around the MacBook. This strips out room / floor / cardboard points that
    otherwise make the real dataset much larger than the object of interest.

    Depth produced by the repo converter is left in CAD units because we call
    generate_from_reconstruction(..., to_mm=False). Since this scene uses
    centimeters, convert the retained depth values to millimeters here.
    """
    bbox_min = CAD_MIN - BBOX_MARGIN_CM
    bbox_max = CAD_MAX + BBOX_MARGIN_CM

    split_dir = GLACE_OUT / split
    init_dir = split_dir / "init"
    depth_dir = split_dir / "depth"

    kept_counts = []

    for init_file in sorted(init_dir.iterdir()):
        stem = init_file.stem
        depth_file = depth_dir / f"{stem}.npy"
        if not depth_file.exists():
            raise FileNotFoundError(depth_file)

        coords = torch.load(init_file, map_location="cpu")
        depth = np.load(depth_file).astype(np.float32, copy=False)

        valid = coords.abs().sum(dim=0) != 0
        inside = (
            (coords[0] >= bbox_min[0]) & (coords[0] <= bbox_max[0]) &
            (coords[1] >= bbox_min[1]) & (coords[1] <= bbox_max[1]) &
            (coords[2] >= bbox_min[2]) & (coords[2] <= bbox_max[2])
        )
        keep = valid & inside
        kept_counts.append(int(keep.sum()))

        filtered_coords = torch.zeros_like(coords)
        filtered_coords[:, keep] = coords[:, keep]
        torch.save(filtered_coords, init_file)

        filtered_depth = np.zeros_like(depth, dtype=np.float32)
        keep_np = keep.numpy()
        filtered_depth[keep_np] = depth[keep_np] * 10.0  # cm -> mm
        np.save(depth_file, filtered_depth)

    print(
        f"{split} object-centric filtering kept pixels "
        f"min/median/max: {min(kept_counts)} / {float(np.median(kept_counts)):.1f} / {max(kept_counts)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_GLACE_OUT)
    parser.add_argument("--nvm", type=Path, default=DEFAULT_NVM_FILE)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_T_SFM_CAD)
    args = parser.parse_args()

    global GLACE_OUT  # used by helper functions above
    GLACE_OUT = args.out
    nvm_file = args.nvm
    image_dir = args.images
    t_sfm_cad = args.matrix

    for required in [nvm_file, image_dir, t_sfm_cad]:
        if not required.exists():
            raise FileNotFoundError(required)

    fail_if_output_not_empty(GLACE_OUT)
    GLACE_OUT.mkdir(parents=True, exist_ok=True)

    print("=== MacBook real -> GLACE conversion ===")
    print("Output:", GLACE_OUT)
    print("NVM:", nvm_file)
    print("Images:", image_dir)
    print("T_sfm_cad:", t_sfm_cad)

    GlaceConversion(
        path_to_glace=GLACE_OUT,
        num_test=0,
        target_height=TARGET_HEIGHT,
    ).generate_from_reconstruction(
        path_to_nvm=nvm_file,
        path_to_images=image_dir,
        T_sfm_cad=np.loadtxt(t_sfm_cad),
        depth_maps=True,
        scene_coordinates=True,
        to_mm=False,
        nn_subsampling=8,
    )

    test_stems = choose_even_test_stems(GLACE_OUT / "train" / "rgb", NUM_TEST)
    for stem in test_stems:
        move_one_stem_to_test(stem)

    filter_object_centric_targets("train")
    filter_object_centric_targets("test")

    (GLACE_OUT / "test_stems_even_v1.txt").write_text("\n".join(test_stems) + "\n")
    (GLACE_OUT / "conversion_notes.txt").write_text(
        "MacBook real dataset notes\n"
        f"- CAD bbox min (cm): {CAD_MIN.tolist()}\n"
        f"- CAD bbox max (cm): {CAD_MAX.tolist()}\n"
        f"- bbox margin (cm): {BBOX_MARGIN_CM.tolist()}\n"
        "- scene coords filtered to padded CAD bbox\n"
        "- depth converted from CAD centimeters to millimeters after filtering\n"
    )

    print("\n=== Final counts ===")
    for split in ["train", "test"]:
        print(split)
        for subdir in SUBDIRS:
            print(f"  {subdir:12}: {count_files(split, subdir)}")
    print("\nTest stems saved:", GLACE_OUT / "test_stems_even_v1.txt")


if __name__ == "__main__":
    main()
