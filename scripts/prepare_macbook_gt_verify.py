"""
Prepare a small MacBook ground-truth render verification set.

It reads the COLMAP reconstruction and the current T_sfm_cad.txt, then writes:
  - queries_verify.txt       (PINHOLE intrinsics, downscaled for faster render)
  - cam_sfm_poses_verify.txt (COLMAP poses)
  - cad_cam_poses_verify.txt (Blender/CAD poses for render_query.py)
  - selected_verify_images.txt

Run with the 3d-localization environment:
    conda run -n prashsynenv python scripts/prepare_macbook_gt_verify.py
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap_model import ColmapModelReader, ColmapModelWriter  # noqa: E402
from model_conversion import ModelConversion  # noqa: E402


COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
GT_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth")
QUERY_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/query")
DEFAULT_MATRIX = GT_DIR / "T_sfm_cad.txt"

DEFAULT_NUM_VERIFY = 12
MAX_RENDER_SIDE = 960


def choose_evenly(names: list[str], count: int) -> list[str]:
    names = sorted(names)
    if len(names) <= count:
        return names
    indices = np.linspace(0, len(names) - 1, count).round().astype(int)
    return [names[i] for i in indices]


def to_pinhole_intrinsics(camera_model: str, width: int, height: int, params: np.ndarray):
    if camera_model == "PINHOLE":
        fx, fy, cx, cy = params
    elif camera_model == "SIMPLE_PINHOLE":
        f, cx, cy = params
        fx = fy = f
    elif camera_model == "SIMPLE_RADIAL":
        f, cx, cy, _k = params
        fx = fy = f
    else:
        raise ValueError(f"Unsupported camera model for rendering: {camera_model}")

    scale = min(1.0, MAX_RENDER_SIDE / max(width, height))
    new_w = int(round(width * scale))
    new_h = int(round(height * scale))
    return "PINHOLE", new_w, new_h, np.array([fx * scale, fy * scale, cx * scale, cy * scale])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--num-verify", type=int, default=DEFAULT_NUM_VERIFY)
    args = parser.parse_args()

    if not args.matrix.exists():
        raise FileNotFoundError(f"Missing registration matrix: {args.matrix}")

    suffix = f"_{args.suffix}" if args.suffix else ""

    GT_DIR.mkdir(parents=True, exist_ok=True)
    QUERY_DIR.mkdir(parents=True, exist_ok=True)

    reader = ColmapModelReader(COLMAP_MODEL)
    names = choose_evenly(reader.get_all_image_names(), args.num_verify)

    intrinsics = {}
    poses_cam_sfm = {}
    for name in names:
        image_id = reader.get_query_image_id(name)
        camera_model, width, height, params = reader.get_query_intrinsics(image_id)
        intrinsics[name] = to_pinhole_intrinsics(camera_model, width, height, params)
        poses_cam_sfm[name] = reader.get_query_pose(image_id)

    converter = ModelConversion(T_sfm_cad=np.loadtxt(args.matrix))
    poses_cad_cam = converter.transform_poses_from_colmap_to_cad_format(
        poses_cam_sfm,
        to_blender_format=True,
    )

    ColmapModelReader.write_intrinsics_text_file(
        intrinsics=intrinsics,
        path_to_output=QUERY_DIR,
        file_name=f"queries_verify{suffix}.txt",
    )
    ColmapModelReader.write_poses_text_file(
        poses=poses_cam_sfm,
        path_to_output=GT_DIR,
        file_name=f"cam_sfm_poses_verify{suffix}.txt",
        quaternion_first=False,
    )
    ColmapModelReader.write_poses_text_file(
        poses=poses_cad_cam,
        path_to_output=GT_DIR,
        file_name=f"cad_cam_poses_verify{suffix}.txt",
        quaternion_first=False,
    )
    (GT_DIR / f"selected_verify_images{suffix}.txt").write_text("\n".join(names) + "\n")

    print("Prepared verification set")
    print("Selected images:", len(names))
    print("matrix:", args.matrix)
    print("queries:", QUERY_DIR / f"queries_verify{suffix}.txt")
    print("sfm poses:", GT_DIR / f"cam_sfm_poses_verify{suffix}.txt")
    print("cad poses:", GT_DIR / f"cad_cam_poses_verify{suffix}.txt")
    print("selected:", GT_DIR / f"selected_verify_images{suffix}.txt")
    print("First few images:")
    for name in names[:5]:
        print(" ", name)


if __name__ == "__main__":
    main()
