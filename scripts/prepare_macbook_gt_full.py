"""
Prepare full MacBook ground-truth rendering files for all registered COLMAP images.

Writes the standard files expected by the 3d-localization workflow:
  - inputs/query/queries.txt
  - ground truth/cam_sfm_poses.txt
  - ground truth/cad_cam_poses.txt

The CAD poses are in Blender camera convention, ready for render_query.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap_model import ColmapModelReader  # noqa: E402
from model_conversion import ModelConversion  # noqa: E402


COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
GT_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth")
QUERY_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/query")
T_SFM_CAD = GT_DIR / "T_sfm_cad.txt"

MAX_RENDER_SIDE = 960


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


def write_intrinsics(path: Path, intrinsics: dict[str, tuple[str, int, int, np.ndarray]]) -> None:
    with path.open("w") as f:
        for name in sorted(intrinsics):
            camera_model, width, height, params = intrinsics[name]
            f.write(f"{name} {camera_model} {width} {height} {' '.join(map(str, params))}\n")


def write_poses(path: Path, poses: dict[str, np.ndarray]) -> None:
    with path.open("w") as f:
        for name in sorted(poses):
            pose = poses[name]
            f.write(f"{name} {' '.join(map(str, pose))}\n")


def main() -> None:
    if not T_SFM_CAD.exists():
        raise FileNotFoundError(f"Missing registration matrix: {T_SFM_CAD}")

    reader = ColmapModelReader(COLMAP_MODEL)
    names = sorted(reader.get_all_image_names())

    intrinsics = {}
    poses_cam_sfm = {}
    for name in names:
        image_id = reader.get_query_image_id(name)
        camera_model, width, height, params = reader.get_query_intrinsics(image_id)
        intrinsics[name] = to_pinhole_intrinsics(camera_model, width, height, params)
        poses_cam_sfm[name] = reader.get_query_pose(image_id)

    converter = ModelConversion(T_sfm_cad=np.loadtxt(T_SFM_CAD))
    poses_cad_cam = converter.transform_poses_from_colmap_to_cad_format(
        poses_cam_sfm,
        to_blender_format=True,
    )

    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    write_intrinsics(QUERY_DIR / "queries.txt", intrinsics)
    write_poses(GT_DIR / "cam_sfm_poses.txt", poses_cam_sfm)
    write_poses(GT_DIR / "cad_cam_poses.txt", poses_cad_cam)
    (GT_DIR / "all_registered_images.txt").write_text("\n".join(names) + "\n")

    print("Prepared full MacBook GT rendering files")
    print("Registered images:", len(names))
    print("queries:", QUERY_DIR / "queries.txt")
    print("cam_sfm:", GT_DIR / "cam_sfm_poses.txt")
    print("cad_cam:", GT_DIR / "cad_cam_poses.txt")
    print("all names:", GT_DIR / "all_registered_images.txt")


if __name__ == "__main__":
    main()
