"""
Render targeted synthetic MacBook views around the hardest real test viewpoints.

This script focuses on the weak side/back/top-ish viewpoints identified in the
baseline failure analysis. It uses the actual GT real test poses as anchor
views, then renders nearby synthetic variants by perturbing azimuth, elevation,
and distance around each hard pose.

Run with Blender:
  blender --background --python scripts/render_macbook_targeted_synth.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))
sys.path.insert(0, str(THREED_LOC_SRC / "blender"))

from renderer import Renderer  # noqa: E402


BLEND_FILE = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")
RENDER_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/database_targeted_v1")
TARGET_NAME = "Model"

GT_POSE_DIR = Path("/home/user/Documents/data/GLACE/macbook_A_real/test/poses")

HARD_VIEW_STEMS = [
    "IMG20260410162833",
    "IMG20260410163816",
    "IMG20260410162901",
    "IMG20260410163651",
    "IMG20260410163838",
    "IMG20260410164129",
    "IMG20260410164420",
    "IMG20260410164329",
    "IMG20260410162809",
]

AZIMUTH_OFFSETS_DEG = [-12, -6, 0, 6, 12]
ELEVATION_OFFSETS_DEG = [-6, 0, 6]
DISTANCE_OFFSETS_CM = [-6, 0, 6]

# Query-camera intrinsics used for the real MacBook sequence.
W = 720
H = 960
FX = 678.3572105947692
FY = 678.3572105947692
CX = 360.0
CY = 480.0


def matrix_center_to_orbit(T: np.ndarray, target_center: np.ndarray) -> tuple[float, float, float]:
    center = T[:3, 3]
    offset = center - target_center
    distance = np.linalg.norm(offset)
    h_angle = math.atan2(offset[1], offset[0])
    v_angle = math.asin(offset[2] / distance)
    return distance, h_angle, v_angle


def make_id(stem: str, da: int, de: int, dd: int) -> str:
    return f"hard_{stem}_da{da:+03d}_de{de:+03d}_dd{dd:+03d}"


def main() -> None:
    if not BLEND_FILE.exists():
        raise FileNotFoundError(BLEND_FILE)

    renderer = Renderer(
        blend_file=str(BLEND_FILE),
        render_dir=str(RENDER_DIR),
        target_name=TARGET_NAME,
        default_image_size=(W, H),
        default_focal_length_mm=35,
    )

    target_center = np.array(renderer.target_center[:], dtype=float)

    total = (
        len(HARD_VIEW_STEMS)
        * len(AZIMUTH_OFFSETS_DEG)
        * len(ELEVATION_OFFSETS_DEG)
        * len(DISTANCE_OFFSETS_CM)
    )

    print("\n=== Targeted MacBook rendering plan ===")
    print("Output:", RENDER_DIR)
    print("Hard stems:", len(HARD_VIEW_STEMS))
    print("Total renders:", total)

    rendered = 0
    for stem in HARD_VIEW_STEMS:
        pose_path = GT_POSE_DIR / f"{stem}.txt"
        T = np.loadtxt(pose_path)

        base_distance, base_h, base_v = matrix_center_to_orbit(T, target_center)
        print(f"\nBase {stem}: distance={base_distance:.2f}, h={math.degrees(base_h):.1f}, v={math.degrees(base_v):.1f}")

        for da in AZIMUTH_OFFSETS_DEG:
            for de in ELEVATION_OFFSETS_DEG:
                for dd in DISTANCE_OFFSETS_CM:
                    distance = max(renderer.target_diagonal / 2 + 5, base_distance + dd)
                    h_angle = base_h + math.radians(da)
                    v_angle = base_v + math.radians(de)

                    pose = renderer.convert_orbit_to_pose(distance, h_angle, v_angle, unit="rad")
                    render_id = make_id(stem, da, de, dd)

                    renderer.set_camera_pose(pose)
                    renderer.set_camera_intrinsics(W, H, FX, "PIX", CX, CY)
                    renderer.set_lighting_pose(pose)
                    renderer.render(render_id)
                    rendered += 1

    print(f"\nFinished targeted rendering. Requested {total}, attempted {rendered}.")
    print("Images dir:", RENDER_DIR / "images")
    print("Depth dir:", RENDER_DIR / "depth")


if __name__ == "__main__":
    main()
