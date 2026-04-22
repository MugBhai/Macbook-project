#!/usr/bin/env python3
"""
Register a holdout night image into the existing MacBook COLMAP scene and
compare its recovered GT pose against the baseline model's predicted pose.

This uses a temporary COLMAP workspace under /tmp and does not modify the
original reconstruction.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
if str(THREED_LOC_SRC) not in sys.path:
    sys.path.insert(0, str(THREED_LOC_SRC))

from colmap_model import ColmapModelReader  # noqa: E402


DEFAULT_IMAGE = Path("/home/user/Documents/macbook_project/02_auto_holdout_candidates/IMG20260410165447.jpg")
EXISTING_IMAGES = Path("/home/user/Documents/data/models/MacBook/Reference/dense/images")
EXISTING_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
REFERENCE_DB = Path("/home/user/3d-localization/models/MacBook/Reference/database.db")
T_SFM_CAD = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")
INFER_SCRIPT = Path("/home/user/Documents/macbook_project/scripts/infer_macbook_single_image_pose.py")
GLACE_ENV_HOOK = "/home/user/anaconda3/etc/profile.d/conda.sh"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def rotation_error_deg(gt_pose: np.ndarray, pred_pose: np.ndarray) -> float:
    gt_r = gt_pose[:3, :3]
    pred_r = pred_pose[:3, :3]
    r_err = pred_r @ gt_r.T
    return float(np.linalg.norm(Rotation.from_matrix(r_err).as_rotvec()) * 180.0 / math.pi)


def translation_error_cm(gt_pose: np.ndarray, pred_pose: np.ndarray) -> float:
    return float(np.linalg.norm(gt_pose[:3, 3] - pred_pose[:3, 3]))


def symlink_tree(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.iterdir()):
        dst = dst_dir / src.name
        if dst.exists():
            continue
        dst.symlink_to(src)


def colmap_pose_vec_to_matrix(pose_cam_sfm: np.ndarray) -> np.ndarray:
    """Convert COLMAP pose vector [tx, ty, tz, qw, qx, qy, qz] to 4x4."""
    assert pose_cam_sfm.shape == (7,), pose_cam_sfm.shape
    tvec = pose_cam_sfm[:3]
    qw, qx, qy, qz = pose_cam_sfm[3:]
    rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = tvec
    return mat


def orthonormalize_rotation(mat3: np.ndarray) -> np.ndarray:
    """Project a near-rotation matrix back onto SO(3)."""
    u, _, vt = np.linalg.svd(mat3)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return rot


def transform_colmap_pose_to_scene(pose_cam_sfm: np.ndarray, t_sfm_cad: np.ndarray) -> np.ndarray:
    """
    Match the real-dataset GLACE conversion:
    COLMAP camera pose -> camera-to-scene pose matrix (CAD frame, non-Blender).
    """
    t_cam_sfm = colmap_pose_vec_to_matrix(pose_cam_sfm)
    t_sfm_cam = np.linalg.inv(t_cam_sfm)
    t_cad_sfm = np.linalg.inv(t_sfm_cad)
    t_cad_cam = t_cad_sfm @ t_sfm_cam
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = orthonormalize_rotation(t_cad_cam[:3, :3])
    out[:3, 3] = t_cad_cam[:3, 3]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--temp-root", type=Path, default=Path("/tmp/macbook_night_registration"))
    parser.add_argument("--sequential-overlap", type=int, default=120)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(args.image)
    if not REFERENCE_DB.exists():
        raise FileNotFoundError(REFERENCE_DB)

    temp_root = args.temp_root
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    image_dir = temp_root / "images"
    symlink_tree(EXISTING_IMAGES, image_dir)

    night_dst = image_dir / args.image.name
    if not night_dst.exists():
        night_dst.symlink_to(args.image)

    database_path = temp_root / "database.db"
    model_out = temp_root / "registered_model"
    pred_npz = temp_root / "predicted_pose.npz"
    shutil.copy2(REFERENCE_DB, database_path)

    # Use the original reconstruction's camera model/params.
    reader = ColmapModelReader(EXISTING_MODEL)
    sample_name = reader.get_all_image_names()[0]
    sample_id = reader.get_query_image_id(sample_name)
    camera_model, width, height, params = reader.get_query_intrinsics(sample_id)
    if camera_model != "SIMPLE_RADIAL":
        raise RuntimeError(f"Unexpected camera model: {camera_model}")
    camera_params = ",".join(map(str, params.tolist()))

    # 1) Predict pose with the baseline model.
    infer_cmd = [
        "bash",
        "-lc",
        (
            f"source {GLACE_ENV_HOOK} && conda activate prashglace3d && "
            f"export MPLCONFIGDIR=/tmp/mpl && "
            f"python3 {INFER_SCRIPT} --image {args.image} --out-npz {pred_npz}"
        ),
    ]
    run(infer_cmd)

    # 2) Reuse the original MacBook COLMAP database so image IDs stay aligned with
    #    the existing sparse model, then append the night image.
    run(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(database_path),
            "--image_path",
            str(image_dir),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            camera_model,
            "--ImageReader.camera_params",
            camera_params,
            "--SiftExtraction.use_gpu",
            "0",
        ]
    )

    run(
        [
            "colmap",
            "sequential_matcher",
            "--database_path",
            str(database_path),
            "--SiftMatching.use_gpu",
            "0",
            "--SequentialMatching.overlap",
            str(args.sequential_overlap),
            "--SequentialMatching.quadratic_overlap",
            "1",
        ]
    )

    model_out.mkdir(parents=True, exist_ok=True)
    run(
        [
            "colmap",
            "image_registrator",
            "--database_path",
            str(database_path),
            "--input_path",
            str(EXISTING_MODEL),
            "--output_path",
            str(model_out),
            "--Mapper.fix_existing_images",
            "1",
        ]
    )

    reg_reader = ColmapModelReader(model_out)
    all_names = reg_reader.get_all_image_names()
    if args.image.name not in all_names:
        print(f"Night image was not registered: {args.image.name}")
        print(f"Temporary workspace kept at: {temp_root}")
        if args.json_out is not None:
            payload = {
                "image": args.image.name,
                "registered": False,
                "temp_root": str(temp_root),
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2))
        return

    image_id = reg_reader.get_query_image_id(args.image.name)
    pose_cam_sfm = reg_reader.get_query_pose(image_id)
    gt_pose_scene = transform_colmap_pose_to_scene(pose_cam_sfm, np.loadtxt(T_SFM_CAD))

    pred_bundle = np.load(pred_npz)
    pred_pose_scene = pred_bundle["predicted_pose_scene"]

    r_err = rotation_error_deg(gt_pose_scene, pred_pose_scene)
    t_err = translation_error_cm(gt_pose_scene, pred_pose_scene)

    if args.json_out is not None:
        payload = {
            "image": args.image.name,
            "registered": True,
            "temp_root": str(temp_root),
            "registered_images": len(all_names),
            "rotation_error_deg": r_err,
            "translation_error_cm": t_err,
            "gt_pose_scene": gt_pose_scene.tolist(),
            "predicted_pose_scene": pred_pose_scene.tolist(),
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2))

    print(f"Night image registered successfully: {args.image.name}")
    print(f"Temporary workspace: {temp_root}")
    print(f"Registered images in output model: {len(all_names)}")
    print("")
    print("GT pose in scene frame:")
    print(gt_pose_scene)
    print("")
    print("Predicted pose in scene frame:")
    print(pred_pose_scene)
    print("")
    print(f"Rotation error: {r_err:.4f} deg")
    print(f"Translation error: {t_err:.4f} cm")


if __name__ == "__main__":
    main()
