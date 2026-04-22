"""
Generate orientation candidates from the current automatic CAD/SfM alignment.

The PCA alignment gets scale and center roughly right, but object orientation can
be flipped because the MacBook is symmetric and the SfM frame is arbitrary.
This writes a small set of candidate T_sfm_cad matrices for overlay testing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


OUT_DIR = Path("/home/user/Documents/macbook_project/06_notes/alignment_candidates")
COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")

CAD_CENTER = np.array([-0.0006, 3.8195, 9.4933])
SCALE = 0.0625


def read_sfm() -> tuple[np.ndarray, np.ndarray]:
    _, _, points3d = read_model(str(COLMAP_MODEL), ext=".bin")
    points = np.asarray([p.xyz for p in points3d.values()], dtype=np.float64)
    colors = np.asarray([p.rgb for p in points3d.values()], dtype=np.float64)
    return points, colors


def robust_core(points: np.ndarray) -> np.ndarray:
    lo = np.percentile(points, 2, axis=0)
    hi = np.percentile(points, 98, axis=0)
    return points[np.all((points >= lo) & (points <= hi), axis=1)]


def pca_axes(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered / len(centered)
    vals, vecs = np.linalg.eigh(cov)
    axes = vecs[:, np.argsort(vals)[::-1]]
    if axes[2, 2] < 0:
        axes[:, 2] *= -1
    axes[:, 1] = np.cross(axes[:, 2], axes[:, 0])
    axes[:, 1] /= np.linalg.norm(axes[:, 1])
    axes[:, 0] = np.cross(axes[:, 1], axes[:, 2])
    axes[:, 0] /= np.linalg.norm(axes[:, 0])
    return axes


def rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def write_candidate(name: str, base_axes: np.ndarray, local_rot: np.ndarray, target_center: np.ndarray) -> None:
    rotation = base_axes @ local_rot
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation * SCALE
    matrix[:3, 3] = target_center - matrix[:3, :3] @ CAD_CENTER
    path = OUT_DIR / f"T_sfm_cad_{name}.txt"
    np.savetxt(path, matrix, fmt="%.10f")
    print(name, path)


def main() -> None:
    points, colors = read_sfm()
    luminance = colors.mean(axis=1)
    object_like = robust_core(points[luminance < 190])
    axes = pca_axes(object_like)
    target_center = np.median(object_like, axis=0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = {
        "pca": np.eye(3),
        "rx180": rot_x(180),
        "ry180": rot_y(180),
        "rz180": rot_z(180),
        "rx180_rz180": rot_x(180) @ rot_z(180),
        "ry180_rz180": rot_y(180) @ rot_z(180),
    }

    for name, local_rot in candidates.items():
        write_candidate(name, axes, local_rot, target_center)


if __name__ == "__main__":
    main()
