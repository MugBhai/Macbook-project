"""
Derive a corrected MacBook CAD->SfM alignment by preserving the currently
chosen orientation while re-estimating scale and translation from COLMAP
points that are likely to belong to the laptop rather than the white board.

This script does not overwrite the active T_sfm_cad.txt. It writes candidate
matrices and a short report into the project workspace so the result can be
validated first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path("/home/user/Documents/macbook_project")
OUT_DIR = PROJECT_ROOT / "06_notes" / "scaled_alignment_candidates"
ACTIVE_T = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")
COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")

THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


# From the imported MacBook CAD blend.
CAD_MIN = np.array([-15.1828, -10.7588, -0.7456], dtype=np.float64)
CAD_MAX = np.array([15.1817, 18.3977, 19.7322], dtype=np.float64)
CAD_CENTER = (CAD_MIN + CAD_MAX) / 2.0
CAD_DIMS = CAD_MAX - CAD_MIN


def robust_core(points: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    return points[np.all((points >= lo) & (points <= hi), axis=1)]


def read_sfm_points() -> tuple[np.ndarray, np.ndarray]:
    _, _, points3d = read_model(str(COLMAP_MODEL), ext=".bin")
    pts = np.asarray([p.xyz for p in points3d.values()], dtype=np.float64)
    colors = np.asarray([p.rgb for p in points3d.values()], dtype=np.float64)
    return pts, colors


def split_rotation_scale(T: np.ndarray) -> tuple[np.ndarray, float]:
    scales = np.array([np.linalg.norm(T[:3, :3][:, i]) for i in range(3)], dtype=np.float64)
    scale = float(scales.mean())
    R = T[:3, :3] / scale
    return R, scale


def build_matrix(R: np.ndarray, s_sfm_cad: float, target_center_sfm: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R * s_sfm_cad
    T[:3, 3] = target_center_sfm - T[:3, :3] @ CAD_CENTER
    return T


def evaluate_candidate(T_sfm_cad: np.ndarray, sfm_points: np.ndarray, mask: np.ndarray) -> dict[str, object]:
    T_cad_sfm = np.linalg.inv(T_sfm_cad)
    subset = sfm_points[mask]
    hom = np.c_[subset, np.ones(len(subset), dtype=np.float64)].T
    cad = (T_cad_sfm @ hom)[:3].T
    cad_core = robust_core(cad)
    dims = cad_core.max(axis=0) - cad_core.min(axis=0)
    center = np.median(cad_core, axis=0)
    xy_scale_error = np.abs((dims[:2] - CAD_DIMS[:2]) / CAD_DIMS[:2])
    return {
        "count": int(len(cad_core)),
        "bbox_min": cad_core.min(axis=0),
        "bbox_max": cad_core.max(axis=0),
        "dims": dims,
        "median": center,
        "xy_rel_error": xy_scale_error,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    current_T = np.loadtxt(ACTIVE_T)
    R_sfm_cad, current_scale = split_rotation_scale(current_T)

    sfm_points, colors = read_sfm_points()

    # These masks try to emphasize the laptop and de-emphasize the white board.
    masks = {
        "lum140_z[-1.5,2]": (colors.mean(axis=1) < 140) & (sfm_points[:, 2] > -1.5) & (sfm_points[:, 2] < 2.0),
        "lum150_z[-1.5,2]": (colors.mean(axis=1) < 150) & (sfm_points[:, 2] > -1.5) & (sfm_points[:, 2] < 2.0),
        "lum170_z[-2,2]": (colors.mean(axis=1) < 170) & (sfm_points[:, 2] > -2.0) & (sfm_points[:, 2] < 2.0),
        "lum170_z[-1,1.5]": (colors.mean(axis=1) < 170) & (sfm_points[:, 2] > -1.0) & (sfm_points[:, 2] < 1.5),
    }

    report_lines = [
        f"Current scale s_sfm_cad: {current_scale:.8f}",
        f"Current scale s_cad_sfm: {1.0 / current_scale:.8f}",
        f"CAD dims (cm): {CAD_DIMS.tolist()}",
        "",
    ]

    for name, mask in masks.items():
        subset = sfm_points[mask]
        if len(subset) < 100:
            report_lines.append(f"{name}: too few points ({len(subset)})")
            continue

        # Remove translation and current scale, keep only orientation.
        local_unscaled = (R_sfm_cad.T @ (subset - current_T[:3, 3]).T).T
        local_core = robust_core(local_unscaled)
        local_dims = local_core.max(axis=0) - local_core.min(axis=0)

        # Use XY dimensions to estimate a laptop-scale transform. Z is too sparse
        # because the COLMAP cloud does not recover the full open-laptop height.
        s_cad_sfm_xy = float(np.mean(CAD_DIMS[:2] / local_dims[:2]))
        s_sfm_cad_xy = 1.0 / s_cad_sfm_xy
        target_center_sfm = np.median(subset, axis=0)

        candidate_T = build_matrix(R_sfm_cad, s_sfm_cad_xy, target_center_sfm)
        candidate_path = OUT_DIR / f"T_sfm_cad_{name}.txt"
        np.savetxt(candidate_path, candidate_T, fmt="%.10f")

        eval_info = evaluate_candidate(candidate_T, sfm_points, mask)

        report_lines.extend(
            [
                f"[{name}]",
                f"mask points: {len(subset)}",
                f"unscaled local dims: {np.round(local_dims, 4).tolist()}",
                f"estimated s_cad_sfm_xy: {s_cad_sfm_xy:.8f}",
                f"estimated s_sfm_cad_xy: {s_sfm_cad_xy:.8f}",
                f"candidate file: {candidate_path}",
                f"candidate dims in CAD frame: {np.round(eval_info['dims'], 4).tolist()}",
                f"candidate median in CAD frame: {np.round(eval_info['median'], 4).tolist()}",
                f"candidate XY rel error: {np.round(eval_info['xy_rel_error'], 4).tolist()}",
                "",
            ]
        )

    report_path = OUT_DIR / "report.txt"
    report_path.write_text("\n".join(report_lines) + "\n")
    print(report_path)
    print(report_path.read_text())


if __name__ == "__main__":
    main()
