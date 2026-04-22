"""
Export T_sfm_cad.txt from the manually aligned Blender scene.

Open the alignment scene in Blender, move/rotate/scale CAD_TO_ALIGN until the
CAD model overlaps the fixed SfM point cloud, save the .blend, then run:

    blender --background "/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend" \
        --python scripts/export_macbook_alignment_matrix.py

The exported matrix is CAD -> SfM, which is what 3d-localization expects as
T_sfm_cad.txt.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


OUT_MATRIX = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad.txt")
PROJECT_COPY = Path("/home/user/Documents/macbook_project/06_notes/T_sfm_cad_last_export.txt")


def main() -> None:
    obj = bpy.data.objects.get("CAD_TO_ALIGN")
    if obj is None:
        raise RuntimeError("Could not find object named CAD_TO_ALIGN.")

    matrix = np.array(obj.matrix_world, dtype=np.float64)

    OUT_MATRIX.parent.mkdir(parents=True, exist_ok=True)
    PROJECT_COPY.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(OUT_MATRIX, matrix, fmt="%.10f")
    np.savetxt(PROJECT_COPY, matrix, fmt="%.10f")

    scale = obj.scale
    loc = obj.location
    rot_deg = tuple(np.degrees(obj.rotation_euler))

    print("Exported CAD -> SfM matrix:")
    print(OUT_MATRIX)
    print("Backup copy:")
    print(PROJECT_COPY)
    print("CAD_TO_ALIGN location:", [round(v, 6) for v in loc])
    print("CAD_TO_ALIGN rotation deg:", [round(v, 6) for v in rot_deg])
    print("CAD_TO_ALIGN scale:", [round(v, 6) for v in scale])
    print("Matrix:")
    for row in matrix:
        print(" ".join(f"{v:.10f}" for v in row))


if __name__ == "__main__":
    main()
