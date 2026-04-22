"""
Render synthetic MacBook CAD views for GLACE training.

Design goals:
  - Follow the repo's normal Blender/Renderer path instead of custom geometry.
  - Bias view coverage toward the weak real test viewpoints we observed:
    low-angle side/back views and a smaller number of higher/top views.
  - Keep the render count substantial but still manageable on one machine.

Output:
  /home/user/Documents/data/evaluation/MacBook A/inputs/database/
    images/
    depth/
    intrinsics/
    poses/
"""

from __future__ import annotations

import sys
from pathlib import Path


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))
sys.path.insert(0, str(THREED_LOC_SRC / "blender"))

from renderer import Renderer  # noqa: E402


BLEND_FILE = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")
RENDER_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/database")
TARGET_NAME = "Model"


def main() -> None:
    if not BLEND_FILE.exists():
        raise FileNotFoundError(BLEND_FILE)

    renderer = Renderer(
        blend_file=str(BLEND_FILE),
        render_dir=str(RENDER_DIR),
        target_name=TARGET_NAME,
        default_image_size=(960, 960),
        default_focal_length_mm=35,
    )

    print("\n=== MacBook synthetic rendering plan ===")
    print("Target diagonal:", renderer.target_diagonal)
    print("Ground height:", renderer.ground_height)
    print("Output:", RENDER_DIR)

    # Pass 1: low-angle views around the object. These directly target the
    # side/back low camera positions that dominate the harder real test frames.
    renderer.render_ground_views(
        distances=[40, 55, 70],
        h_steps=36,
        heights=[2, 6, 12],
        focal_lengths=[28, 35],
        v_offsets_deg=[0],
        h_offsets_deg=[0],
    )

    # Pass 2: more viewpoint variety around the same low/medium distances.
    renderer.render_ground_views(
        distances=[45, 60],
        h_steps=36,
        heights=[4, 10, 18],
        focal_lengths=[45],
        v_offsets_deg=[-12, 0, 12],
        h_offsets_deg=[-12, 0, 12],
    )

    # Pass 3: higher / top-ish views to cover the few elevated harder cases.
    renderer.render_orbit_views(
        h_steps=24,
        v_angles_deg=[25, 40, 55],
        distances=[55, 75],
        focal_lengths=[28, 45],
        f_unit="MM",
    )

    print("\nFinished rendering synthetic MacBook views.")
    print("Images dir:", RENDER_DIR / "images")
    print("Depth dir:", RENDER_DIR / "depth")


if __name__ == "__main__":
    main()
