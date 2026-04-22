"""
Export the imported MacBook CAD model from the clean BLEND as a PLY mesh.

Run with:
    blender --background --python scripts/export_macbook_cad_ply.py
"""

from __future__ import annotations

from pathlib import Path

import bpy


BLEND_PATH = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")
PLY_OUT = Path("/home/user/Documents/data/models/MacBook/A/macbook_cad_model.ply")


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))

    model = bpy.data.objects["Model"]
    meshes = [obj for obj in model.children_recursive if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("Model has no mesh children to export.")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]

    PLY_OUT.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(bpy.ops.wm, "ply_export"):
        bpy.ops.wm.ply_export(filepath=str(PLY_OUT), export_selected_objects=True)
    else:
        bpy.ops.export_mesh.ply(filepath=str(PLY_OUT), use_selection=True)

    print(f"Exported {len(meshes)} mesh objects to {PLY_OUT}")


if __name__ == "__main__":
    main()
