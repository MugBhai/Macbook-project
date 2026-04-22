#!/usr/bin/env python3
"""
Generate small object-centric refinement candidates around the current
MacBook T_sfm_cad alignment without touching the active matrix.

Candidates preserve scale and apply small rigid motions in the CAD frame
around the laptop center, which is the right way to refine object alignment
instead of re-solving from the whole room geometry.
"""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np


PROJECT_ROOT = Path("/home/user/Documents/macbook_project")
OUT_DIR = PROJECT_ROOT / "07_alignment_validation" / "refinement_candidates"
ACTIVE_T = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")

# From the imported MacBook CAD blend.
CAD_CENTER = np.array([-0.00055, 3.81945, 9.49330], dtype=np.float64)


def txyz(tx: float, ty: float, tz: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [tx, ty, tz]
    return T


def rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    return T


def ry(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return T


def rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    return T


def centered(delta_rot: np.ndarray, delta_t: np.ndarray | None = None) -> np.ndarray:
    """Apply local CAD-frame rotation around CAD_CENTER plus optional translation."""
    T = txyz(*CAD_CENTER) @ delta_rot @ txyz(*(-CAD_CENTER))
    if delta_t is not None:
        T = txyz(*delta_t) @ T
    return T


def write_candidate(name: str, delta_cad: np.ndarray, active_t: np.ndarray) -> None:
    active_t_cad_sfm = np.linalg.inv(active_t)
    candidate_t_cad_sfm = delta_cad @ active_t_cad_sfm
    candidate_t_sfm_cad = np.linalg.inv(candidate_t_cad_sfm)
    out_path = OUT_DIR / f"T_sfm_cad_{name}.txt"
    np.savetxt(out_path, candidate_t_sfm_cad, fmt="%.10f")
    print(name, out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    active_t = np.loadtxt(ACTIVE_T)

    candidates = {
        "active": np.eye(4, dtype=np.float64),
        "tx_m2": centered(np.eye(4), np.array([-2.0, 0.0, 0.0])),
        "tx_p2": centered(np.eye(4), np.array([2.0, 0.0, 0.0])),
        "ty_m2": centered(np.eye(4), np.array([0.0, -2.0, 0.0])),
        "ty_p2": centered(np.eye(4), np.array([0.0, 2.0, 0.0])),
        "tz_m1p5": centered(np.eye(4), np.array([0.0, 0.0, -1.5])),
        "tz_p1p5": centered(np.eye(4), np.array([0.0, 0.0, 1.5])),
        "yaw_m4": centered(rz(-4.0)),
        "yaw_p4": centered(rz(4.0)),
        "pitch_m4": centered(ry(-4.0)),
        "pitch_p4": centered(ry(4.0)),
        "roll_m4": centered(rx(-4.0)),
        "roll_p4": centered(rx(4.0)),
    }

    for name, delta in candidates.items():
        write_candidate(name, delta, active_t)


if __name__ == "__main__":
    main()
