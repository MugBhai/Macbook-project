"""
Import the Sketchfab MacBook GLTF into Blender and save a clean project BLEND.

Run with:
    blender --background --python scripts/import_macbook_gltf.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy


GLTF_PATH = Path("/home/user/Downloads/macbook_air_m4/scene.gltf")
BLEND_OUT = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def ensure_camera_and_light() -> None:
    if "Camera" not in bpy.data.objects:
        bpy.ops.object.camera_add(location=(0.0, -80.0, 35.0), rotation=(math.radians(65.0), 0.0, 0.0))
        bpy.context.object.name = "Camera"

    if "Light" not in bpy.data.objects:
        bpy.ops.object.light_add(type="SUN", location=(0.0, -30.0, 80.0))
        bpy.context.object.name = "Light"
    else:
        bpy.data.objects["Light"].data.type = "SUN"

    bpy.data.objects["Light"].data.energy = 3.0


def wrap_meshes_in_model_empty() -> None:
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects were imported from the GLTF.")

    model = bpy.data.objects.new("Model", None)
    bpy.context.collection.objects.link(model)

    for obj in meshes:
        obj.parent = model


def set_units_to_centimeters() -> None:
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 0.01
    bpy.context.scene.unit_settings.length_unit = "CENTIMETERS"


def print_summary() -> None:
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    materials = list(bpy.data.materials)
    images = [img for img in bpy.data.images if img.filepath]

    print("=== MacBook GLTF import summary ===")
    print(f"GLTF: {GLTF_PATH}")
    print(f"BLEND: {BLEND_OUT}")
    print(f"Mesh objects: {len(meshes)}")
    print(f"Materials: {len(materials)}")
    print(f"Texture/image datablocks: {len(images)}")
    print("Objects:")
    for obj in bpy.data.objects:
        print(f"  {obj.name} ({obj.type})")
    print("Materials:")
    for mat in materials:
        print(f"  {mat.name}")
    print("Images:")
    for img in images:
        print(f"  {img.name}: {img.filepath}")


def main() -> None:
    if not GLTF_PATH.exists():
        raise FileNotFoundError(GLTF_PATH)

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(GLTF_PATH))
    set_units_to_centimeters()
    wrap_meshes_in_model_empty()
    ensure_camera_and_light()

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    print_summary()
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print("Saved clean MacBook BLEND.")


if __name__ == "__main__":
    main()
