"""
Create a Blender scene for manually aligning the MacBook CAD model to COLMAP SfM.

This does not create the final T_sfm_cad.txt by itself. It prepares a visual
scene containing:
  - CAD_TO_ALIGN: the MacBook CAD hierarchy, initially roughly scaled/centered.
  - SFM_POINTS_CORE: a sampled COLMAP sparse point cloud.
  - SFM_CAMERAS: camera-center markers from the COLMAP reconstruction.

Run:
    blender --background --python scripts/create_macbook_alignment_scene.py

Then open the saved .blend in Blender GUI and adjust CAD_TO_ALIGN only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


PROJECT_ROOT = Path("/home/user/Documents/macbook_project")
CAD_BLEND = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")
COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
ALIGNMENT_BLEND = Path(
    "/home/user/Documents/data/evaluation/MacBook A/ground truth/macbook_alignment.blend"
)

THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


def make_material(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    return mat


def bbox_from_objects(objects: list[bpy.types.Object]) -> tuple[np.ndarray, np.ndarray]:
    mins = []
    maxs = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            mins.append(np.asarray(world[:], dtype=np.float64))
            maxs.append(np.asarray(world[:], dtype=np.float64))
    if not mins:
        raise RuntimeError("No mesh bounding boxes found for CAD model.")
    arr_min = np.min(np.asarray(mins), axis=0)
    arr_max = np.max(np.asarray(maxs), axis=0)
    return arr_min, arr_max


def create_cross_mesh(
    name: str,
    points: np.ndarray,
    size: float,
    material: bpy.types.Material,
    max_points: int | None = None,
) -> bpy.types.Object:
    if max_points is not None and len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points).astype(int)
        points = points[idx]

    verts: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []
    axes = np.eye(3) * size

    for point in points:
        base = len(verts)
        for axis in axes:
            p0 = point - axis
            p1 = point + axis
            verts.append(tuple(p0.tolist()))
            verts.append(tuple(p1.tolist()))
        edges.extend([(base, base + 1), (base + 2, base + 3), (base + 4, base + 5)])

    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, edges, [])
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.show_name = True
    obj.display_type = "WIRE"
    return obj


def read_colmap_points_and_cameras() -> tuple[np.ndarray, np.ndarray]:
    cameras, images, points3d = read_model(str(COLMAP_MODEL), ext=".bin")
    if not points3d:
        raise RuntimeError(f"No COLMAP points found in {COLMAP_MODEL}")
    if not images:
        raise RuntimeError(f"No COLMAP images found in {COLMAP_MODEL}")

    points = np.asarray([p.xyz for p in points3d.values()], dtype=np.float64)
    centers = []
    for image in images.values():
        rotation = image.qvec2rotmat()
        center = -rotation.T @ image.tvec
        centers.append(center)
    return points, np.asarray(centers, dtype=np.float64)


def percentile_core(points: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    mask = np.all((points >= lo) & (points <= hi), axis=1)
    return points[mask]


def main() -> None:
    if not CAD_BLEND.exists():
        raise FileNotFoundError(CAD_BLEND)
    if not COLMAP_MODEL.exists():
        raise FileNotFoundError(COLMAP_MODEL)

    bpy.ops.wm.open_mainfile(filepath=str(CAD_BLEND))

    model = bpy.data.objects.get("Model")
    if model is None:
        raise RuntimeError("Expected an object named 'Model' in the CAD blend.")

    model.name = "CAD_TO_ALIGN"
    model.show_name = True

    cad_children = [obj for obj in bpy.data.objects if obj.parent == model and obj.type == "MESH"]
    cad_min, cad_max = bbox_from_objects(cad_children)
    cad_center = (cad_min + cad_max) / 2.0
    cad_dims = cad_max - cad_min

    sfm_points, camera_centers = read_colmap_points_and_cameras()
    sfm_core = percentile_core(sfm_points)
    camera_center_mean = np.mean(camera_centers, axis=0)
    camera_dims = np.ptp(camera_centers, axis=0)

    # Rough initial guess. COLMAP scale is arbitrary, so this only makes the
    # objects visible together. The user still must manually refine it.
    initial_scale = 0.06
    model.location = camera_center_mean - initial_scale * cad_center
    model.scale = (initial_scale, initial_scale, initial_scale)
    model.rotation_euler = (0.0, 0.0, 0.0)

    sfm_mat = make_material("SFM points - green", (0.0, 1.0, 0.25, 1.0))
    cam_mat = make_material("COLMAP camera centers - yellow", (1.0, 0.85, 0.05, 1.0))

    sfm_diag = float(np.linalg.norm(np.ptp(sfm_core, axis=0)))
    point_size = max(sfm_diag / 1200.0, 0.01)
    camera_size = max(float(np.linalg.norm(camera_dims)) / 120.0, point_size * 4.0)

    sfm_obj = create_cross_mesh(
        "SFM_POINTS_CORE",
        sfm_core,
        point_size,
        sfm_mat,
        max_points=12000,
    )
    sfm_obj.lock_location = (True, True, True)
    sfm_obj.lock_rotation = (True, True, True)
    sfm_obj.lock_scale = (True, True, True)

    cam_obj = create_cross_mesh(
        "SFM_CAMERAS",
        camera_centers,
        camera_size,
        cam_mat,
        max_points=None,
    )
    cam_obj.lock_location = (True, True, True)
    cam_obj.lock_rotation = (True, True, True)
    cam_obj.lock_scale = (True, True, True)

    # Add a simple text reminder inside the scene.
    font_curve = bpy.data.curves.new("ALIGNMENT_INSTRUCTIONS", "FONT")
    font_curve.body = (
        "Move/rotate/scale CAD_TO_ALIGN only. Keep SFM_POINTS_CORE and "
        "SFM_CAMERAS fixed. Then run export_macbook_alignment_matrix.py."
    )
    font_curve.size = 0.25
    text_obj = bpy.data.objects.new("ALIGNMENT_INSTRUCTIONS", font_curve)
    text_obj.location = tuple((camera_center_mean + np.array([0.0, 0.0, 2.0])).tolist())
    bpy.context.collection.objects.link(text_obj)

    # Camera and light for opening the scene.
    if "Camera" not in bpy.data.objects:
        bpy.ops.object.camera_add()
    camera = bpy.data.objects["Camera"]
    camera.location = tuple((camera_center_mean + np.array([0.0, -8.0, 4.0])).tolist())
    camera.rotation_euler = (np.radians(62.0), 0.0, 0.0)
    bpy.context.scene.camera = camera

    if "Light" not in bpy.data.objects:
        bpy.ops.object.light_add(type="AREA")
        bpy.context.object.name = "Light"
    light = bpy.data.objects["Light"]
    light.location = tuple((camera_center_mean + np.array([0.0, -4.0, 5.0])).tolist())
    if hasattr(light.data, "energy"):
        light.data.energy = 500

    ALIGNMENT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ALIGNMENT_BLEND))

    print("Saved alignment scene:", ALIGNMENT_BLEND)
    print("CAD bbox min:", np.round(cad_min, 4).tolist())
    print("CAD bbox max:", np.round(cad_max, 4).tolist())
    print("CAD bbox dims:", np.round(cad_dims, 4).tolist())
    print("SfM points:", len(sfm_points), "core shown:", len(sfm_core))
    print("SfM core bbox min:", np.round(sfm_core.min(axis=0), 4).tolist())
    print("SfM core bbox max:", np.round(sfm_core.max(axis=0), 4).tolist())
    print("COLMAP camera centers:", len(camera_centers))
    print("Initial CAD_TO_ALIGN location:", np.round(np.asarray(model.location[:]), 4).tolist())
    print("Initial CAD_TO_ALIGN scale:", np.round(np.asarray(model.scale[:]), 4).tolist())


if __name__ == "__main__":
    main()
