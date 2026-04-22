#!/usr/bin/env python3
"""
Create a workspace-only neutralized MacBook blend for alignment review.

This does not touch the live production blend. It copies the MacBook scene into
the project workspace, removes distracting textures by replacing all mesh
materials with simple gray materials, darkens the world background, and keeps
the same geometry/camera/light names used by the rendering scripts.

Run with Blender:
    blender --background --python scripts/create_macbook_neutral_probe_blend.py
"""

from __future__ import annotations

from pathlib import Path
import bpy


SOURCE_BLEND = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")
OUT_DIR = Path("/home/user/Documents/macbook_project/07_alignment_validation/probe_assets")
OUT_BLEND = OUT_DIR / "MacBook_A_neutral_probe.blend"


def ensure_material(name: str, rgba: tuple[float, float, float, float], roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    if bsdf is None:
        tree.nodes.clear()
        output = tree.nodes.new(type="ShaderNodeOutputMaterial")
        bsdf = tree.nodes.new(type="ShaderNodeBsdfPrincipled")
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def looks_like_screen(obj: bpy.types.Object) -> bool:
    name = obj.name.lower()
    if "screen" in name or "display" in name or "monitor" in name:
        return True
    dims = obj.dimensions
    # Thin wide/tall panel heuristic for display meshes.
    return dims.z < 1.5 and max(dims.x, dims.y) > 15.0 and min(dims.x, dims.y) > 8.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(SOURCE_BLEND))

    body_mat = ensure_material("AlignmentProbe_BodyGray", (0.42, 0.44, 0.47, 1.0), 0.55)
    screen_mat = ensure_material("AlignmentProbe_ScreenDark", (0.06, 0.06, 0.07, 1.0), 0.9)

    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        target_mat = screen_mat if looks_like_screen(obj) else body_mat
        if len(obj.data.materials) == 0:
            obj.data.materials.append(target_mat)
        else:
            for idx in range(len(obj.data.materials)):
                obj.data.materials[idx] = target_mat

    scene = bpy.context.scene
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.16, 0.16, 0.16, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Slightly soften the default sun so silhouette/geometry dominates.
    light = bpy.data.objects.get("Light")
    if light is not None and light.type == "LIGHT":
        light.data.type = "SUN"
        light.data.energy = 2.0

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print("Saved neutral probe blend:", OUT_BLEND)


if __name__ == "__main__":
    main()
