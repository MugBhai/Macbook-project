"""
Prepare a local, workspace-only verification set for a candidate T_sfm_cad.

This mirrors the earlier GT verification flow but writes everything into the
project workspace so we can test a candidate matrix without touching the live
ground-truth folder yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap_model import ColmapModelReader  # noqa: E402
from model_conversion import ModelConversion  # noqa: E402


COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
OUT_DIR = Path("/home/user/Documents/macbook_project/07_alignment_validation")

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


def write_intrinsics_text_file(intrinsics: dict[str, tuple], out_path: Path) -> None:
    lines = []
    for name in sorted(intrinsics):
        camera_model, width, height, params = intrinsics[name]
        params_txt = " ".join(f"{v:.8f}" for v in params.tolist())
        lines.append(f"{name} {camera_model} {width} {height} {params_txt}")
    out_path.write_text("\n".join(lines) + "\n")


def write_pose_text_file(poses: dict[str, np.ndarray], out_path: Path) -> None:
    lines = []
    for name in sorted(poses):
        pose = poses[name]
        vals = " ".join(f"{float(v):.8f}" for v in pose.tolist())
        lines.append(f"{name} {vals}")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--num-verify", type=int, default=DEFAULT_NUM_VERIFY)
    parser.add_argument("--selected-file", type=Path, default=None)
    parser.add_argument("--colmap-model", type=Path, default=COLMAP_MODEL)
    args = parser.parse_args()

    if not args.matrix.exists():
        raise FileNotFoundError(args.matrix)
    if not args.colmap_model.exists():
        raise FileNotFoundError(args.colmap_model)

    run_dir = OUT_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    reader = ColmapModelReader(args.colmap_model)
    if args.selected_file is not None:
        if not args.selected_file.exists():
            raise FileNotFoundError(args.selected_file)
        names = [line.strip() for line in args.selected_file.read_text().splitlines() if line.strip()]
    else:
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

    queries_path = run_dir / "queries_verify.txt"
    poses_path = run_dir / "cad_cam_poses_verify.txt"
    selected_path = run_dir / "selected_verify_images.txt"

    write_intrinsics_text_file(intrinsics, queries_path)
    write_pose_text_file(poses_cad_cam, poses_path)
    selected_path.write_text("\n".join(names) + "\n")

    print("Prepared local verification set")
    print("matrix:", args.matrix)
    print("colmap_model:", args.colmap_model)
    print("tag:", args.tag)
    print("queries:", queries_path)
    print("poses:", poses_path)
    print("selected:", selected_path)


if __name__ == "__main__":
    main()
