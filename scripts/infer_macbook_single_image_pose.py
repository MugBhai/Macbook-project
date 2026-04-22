#!/usr/bin/env python3
"""
Infer the camera pose of a single MacBook image using the baseline real-only model.

This is inference-only. It predicts a pose for an arbitrary real image, but it
does not compute numeric pose accuracy unless ground truth is provided
separately.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from scipy.spatial.transform import Rotation


GLACE_ROOT = Path("/home/user/glace-3d")
if str(GLACE_ROOT) not in sys.path:
    sys.path.insert(0, str(GLACE_ROOT))

import dsacstar  # noqa: E402
from ace_network import Regressor  # noqa: E402
from dataset import CamLocDataset  # noqa: E402


DEFAULT_IMAGE = Path("/home/user/Documents/macbook_project/02_auto_holdout_candidates/IMG20260410165447.jpg")
DEFAULT_MODEL = GLACE_ROOT / "output" / "macbook_A_real_v1.pt"
DEFAULT_ENCODER = GLACE_ROOT / "ace_encoder_pretrained.pt"
FEATURE_EXTRACT = GLACE_ROOT / "datasets" / "extract_features.py"
FEATURE_CHECKPOINT = Path("/home/user/Downloads/CVPR23_DeitS_Rerank.pth")

# Derived from the MacBook query calibration:
# 720x960 with fx=fy=678.3572105947692, cx=360, cy=480
# scaled to the raw 3072x4096 portrait images => factor = 4096 / 960
DEFAULT_FX = 2894.324098537682
DEFAULT_FY = 2894.324098537682
DEFAULT_CX = 1536.0
DEFAULT_CY = 2048.0


def write_intrinsics(path: Path, fx: float, fy: float, cx: float, cy: float) -> None:
    k = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.savetxt(path, k, fmt="%.10f")


def write_dummy_pose(path: Path) -> None:
    np.savetxt(path, np.eye(4, dtype=np.float32), fmt="%.10f")


def quaternion_from_rotation_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    axis_angle = torch.from_numpy(Rotation.from_matrix(r).as_rotvec()).float()
    angle = float(torch.norm(axis_angle))
    if angle < 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    axis = axis_angle / angle
    q_w = math.cos(angle * 0.5)
    q_xyz = math.sin(angle * 0.5) * axis
    return float(q_w), float(q_xyz[0]), float(q_xyz[1]), float(q_xyz[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--fx", type=float, default=DEFAULT_FX)
    parser.add_argument("--fy", type=float, default=DEFAULT_FY)
    parser.add_argument("--cx", type=float, default=DEFAULT_CX)
    parser.add_argument("--cy", type=float, default=DEFAULT_CY)
    parser.add_argument("--hypotheses", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--inlieralpha", type=float, default=100.0)
    parser.add_argument("--maxpixelerror", type=float, default=100.0)
    parser.add_argument("--out-npz", type=Path, default=None)
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(args.image)

    device = torch.device("cuda")

    with tempfile.TemporaryDirectory(prefix="macbook_single_pose_") as tmp_str:
        tmp_root = Path(tmp_str)
        test_root = tmp_root / "test"
        rgb_dir = test_root / "rgb"
        pose_dir = test_root / "poses"
        calib_dir = test_root / "calibration"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        pose_dir.mkdir(parents=True, exist_ok=True)
        calib_dir.mkdir(parents=True, exist_ok=True)

        image_dst = rgb_dir / args.image.name
        shutil.copy2(args.image, image_dst)
        write_dummy_pose(pose_dir / f"{args.image.stem}.txt")
        write_intrinsics(calib_dir / f"{args.image.stem}.txt", args.fx, args.fy, args.cx, args.cy)

        subprocess.run(
            [
                "python3",
                str(FEATURE_EXTRACT),
                str(tmp_root),
                "--checkpoint",
                str(FEATURE_CHECKPOINT),
            ],
            check=True,
        )

        dataset = CamLocDataset(test_root, mode=0, image_height=480, feat_name="features.npy")
        loader = DataLoader(dataset, shuffle=False, num_workers=1)

        encoder_state_dict = torch.load(args.encoder, map_location="cpu")
        head_state_dict = torch.load(args.model, map_location="cpu")
        network = Regressor.create_from_split_state_dict(encoder_state_dict, head_state_dict).to(device)
        network.eval()

        for image_B1HW, _, _, _, intrinsics_B33, _, _, filenames, global_feat, _ in loader:
            image_B1HW = image_B1HW.to(device, non_blocking=True)
            global_feat = global_feat.to(device, non_blocking=True)

            with torch.no_grad():
                with autocast(enabled=True):
                    scene_coordinates_B3HW = network(image_B1HW, global_feat)

            scene_coordinates_3HW = scene_coordinates_B3HW.float().cpu()[0]
            intrinsics_33 = intrinsics_B33[0]
            focal_length = intrinsics_33[0, 0].item()
            pp_x = intrinsics_33[0, 2].item()
            pp_y = intrinsics_33[1, 2].item()

            out_pose = torch.zeros((4, 4))
            inlier_count = dsacstar.forward_rgb(
                scene_coordinates_3HW.unsqueeze(0),
                out_pose,
                args.hypotheses,
                args.threshold,
                focal_length,
                pp_x,
                pp_y,
                args.inlieralpha,
                args.maxpixelerror,
                network.OUTPUT_SUBSAMPLE,
            )

            out_pose_np = out_pose.numpy()
            inv_pose_np = np.linalg.inv(out_pose_np)
            q = quaternion_from_rotation_matrix(inv_pose_np[:3, :3])
            t = inv_pose_np[:3, 3]

            print(f"Image: {Path(filenames[0]).name}")
            print(f"Inlier count: {float(inlier_count):.4f}")
            print("\nPredicted pose matrix (scene frame):")
            print(out_pose_np)
            print("\nInverse pose matrix (log-style):")
            print(inv_pose_np)
            print(
                "\nInverse pose as quaternion + translation:\n"
                f"qw={q[0]:.8f} qx={q[1]:.8f} qy={q[2]:.8f} qz={q[3]:.8f} "
                f"tx={t[0]:.8f} ty={t[1]:.8f} tz={t[2]:.8f}"
            )

            if args.out_npz is not None:
                args.out_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    args.out_npz,
                    image_name=Path(filenames[0]).name,
                    inlier_count=float(inlier_count),
                    predicted_pose_scene=out_pose_np,
                    predicted_pose_inverse=inv_pose_np,
                    quaternion=np.array(q, dtype=np.float64),
                    translation=t.astype(np.float64),
                )
                print(f"\nSaved prediction bundle to: {args.out_npz}")


if __name__ == "__main__":
    main()
