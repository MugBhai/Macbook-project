"""
Apply a rough PCA-based CAD -> SfM alignment in the Blender alignment scene.

This is an INITIAL GUESS only. It aligns:
  - CAD vertical axis to the SfM vertical-ish PCA normal
  - CAD in-plane axes to the dominant SfM point-cloud axes
  - CAD center to the dense central SfM point cluster
  - CAD scale using the known capture distance heuristic

The result must still be checked with GT renders/overlays.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


ALIGNMENT_BLEND = Path(
    "/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend"
)
OUT_INITIAL = Path(
    "/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad_initial.txt"
)

THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")


def bbox_in_parent_space(
    parent: bpy.types.Object, objects: list[bpy.types.Object]
) -> tuple[np.ndarray, np.ndarray]:
    mins = []
    maxs = []
    parent_inv = parent.matrix_world.inverted()
    for obj in objects:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            local = parent_inv @ world
            mins.append(np.asarray(local[:], dtype=np.float64))
            maxs.append(np.asarray(local[:], dtype=np.float64))
    return np.min(mins, axis=0), np.max(maxs, axis=0)


def read_sfm() -> tuple[np.ndarray, np.ndarray]:
    _, images, points3d = read_model(str(COLMAP_MODEL), ext=".bin")
    points = np.asarray([p.xyz for p in points3d.values()], dtype=np.float64)
    colors = np.asarray([p.rgb for p in points3d.values()], dtype=np.float64)

    centers = []
    for image in images.values():
        rotation = image.qvec2rotmat()
        centers.append(-rotation.T @ image.tvec)

    return points, colors, np.asarray(centers, dtype=np.float64)


def robust_core(points: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    return points[np.all((points >= lo) & (points <= hi), axis=1)]


def pca_axes(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered / len(centered)
    vals, vecs = np.linalg.eigh(cov)
    axes = vecs[:, np.argsort(vals)[::-1]]
    # Make the vertical-ish axis point toward +Z in the current SfM view.
    if axes[2, 2] < 0:
        axes[:, 2] *= -1
    # Keep a right-handed frame.
    axes[:, 1] = np.cross(axes[:, 2], axes[:, 0])
    axes[:, 1] /= np.linalg.norm(axes[:, 1])
    axes[:, 0] = np.cross(axes[:, 1], axes[:, 2])
    axes[:, 0] /= np.linalg.norm(axes[:, 0])
    return axes


def make_matrix(rotation: np.ndarray, scale: float, translation: np.ndarray) -> Matrix:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rotation * scale
    mat[:3, 3] = translation
    return Matrix(mat.tolist())


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(ALIGNMENT_BLEND))

    model = bpy.data.objects.get("CAD_TO_ALIGN")
    if model is None:
        raise RuntimeError("CAD_TO_ALIGN not found in alignment scene.")

    children = [obj for obj in bpy.data.objects if obj.parent == model and obj.type == "MESH"]
    cad_min, cad_max = bbox_in_parent_space(model, children)
    cad_center = (cad_min + cad_max) / 2.0

    sfm_points, sfm_colors, camera_centers = read_sfm()
    luminance = sfm_colors.mean(axis=1)
    # Dark/mid points include keyboard, screen, body edges, and shadows. They
    # usually describe the laptop better than the white cardboard.
    object_like = sfm_points[luminance < 190]
    object_like = robust_core(object_like, 2.0, 98.0)
    axes = pca_axes(object_like)

    # SfM has arbitrary scale. Based on capture distance (~40-80 cm) and camera
    # orbit radius (~3-5 SfM units), one SfM unit is roughly 15-18 cm.
    scale = 0.0625

    target_center = np.median(object_like, axis=0)
    translation = target_center - scale * (axes @ cad_center)

    model.matrix_world = make_matrix(axes, scale, translation)

    np.savetxt(OUT_INITIAL, np.asarray(model.matrix_world, dtype=np.float64), fmt="%.10f")
    bpy.ops.wm.save_as_mainfile(filepath=str(ALIGNMENT_BLEND))

    print("Applied PCA rough alignment to:", ALIGNMENT_BLEND)
    print("Wrote rough matrix:", OUT_INITIAL)
    print("CAD center:", np.round(cad_center, 4).tolist())
    print("Target SfM center:", np.round(target_center, 4).tolist())
    print("Scale:", scale)
    print("Rotation axes:")
    print(np.round(axes, 6))
    print("Translation:", np.round(translation, 6).tolist())
    print("Reminder: this is only an initial guess. Verify with overlays.")


if __name__ == "__main__":
    main()
