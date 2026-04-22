#!/usr/bin/env python3
"""
Estimate the CAD alignment for a masked COLMAP reconstruction by matching its
camera centers to the existing unmasked reconstruction, then inheriting the
already-validated CAD alignment into the new SfM frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
if str(THREED_LOC_SRC) not in sys.path:
    sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


OLD_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
NEW_MODEL = Path("/tmp/macbook_masked_alignment/reconstruction_v1/sparse/0")
ACTIVE_T = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")
OUT_DIR = Path("/home/user/Documents/macbook_project/07_alignment_validation/masked_reconstruction")


def camera_centers_by_name(model_path: Path) -> dict[str, np.ndarray]:
    _cams, images, _pts = read_model(str(model_path), ext=".bin")
    centers = {}
    for image in images.values():
        R = image.qvec2rotmat()
        c = -R.T @ image.tvec
        centers[image.name] = c.astype(np.float64)
    return centers


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    assert src.shape == dst.shape
    n, dim = src.shape
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    var_src = np.sum(src_c**2) / n
    scale = float(np.trace(np.diag(D) @ S) / var_src)
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def build_similarity(scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = t
    return T


def rms_alignment(src: np.ndarray, dst: np.ndarray, T: np.ndarray) -> float:
    pred = (T[:3, :3] @ src.T).T + T[:3, 3]
    return float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-model", type=Path, default=OLD_MODEL)
    parser.add_argument("--new-model", type=Path, default=NEW_MODEL)
    parser.add_argument("--active-matrix", type=Path, default=ACTIVE_T)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    old_centers = camera_centers_by_name(args.old_model)
    new_centers = camera_centers_by_name(args.new_model)

    common = sorted(set(old_centers) & set(new_centers))
    if len(common) < 8:
        raise RuntimeError(f"Too few common registered images: {len(common)}")

    new_pts = np.asarray([new_centers[name] for name in common], dtype=np.float64)
    old_pts = np.asarray([old_centers[name] for name in common], dtype=np.float64)

    scale, R, t = umeyama(new_pts, old_pts)
    T_new_old = build_similarity(scale, R, t)
    T_old_cad = np.loadtxt(args.active_matrix)
    T_new_cad = T_old_cad @ T_new_old

    np.savetxt(args.out_dir / "T_new_to_old.txt", T_new_old, fmt="%.10f")
    np.savetxt(args.out_dir / "T_masked_sfm_cad.txt", T_new_cad, fmt="%.10f")

    report = [
        f"common_images: {len(common)}",
        f"scale_new_to_old: {scale:.10f}",
        f"rms_camera_center_error_cm: {rms_alignment(new_pts, old_pts, T_new_old):.6f}",
        f"T_new_to_old: {args.out_dir / 'T_new_to_old.txt'}",
        f"T_masked_sfm_cad: {args.out_dir / 'T_masked_sfm_cad.txt'}",
    ]
    report_path = args.out_dir / "report.txt"
    report_path.write_text("\n".join(report) + "\n")
    print(report_path.read_text())


if __name__ == "__main__":
    main()
