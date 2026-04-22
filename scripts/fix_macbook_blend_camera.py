"""Ensure the MacBook CAD blend has an active scene camera and light."""

from pathlib import Path

import bpy


BLEND = Path("/home/user/Documents/data/models/MacBook/A/MacBook A.blend")


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))

    camera = bpy.data.objects.get("Camera")
    if camera is None or camera.type != "CAMERA":
        if camera is not None:
            bpy.data.objects.remove(camera, do_unlink=True)
        bpy.ops.object.camera_add(location=(0, -60, 35), rotation=(1.05, 0, 0))
        camera = bpy.context.object
        camera.name = "Camera"

    light = bpy.data.objects.get("Light")
    if light is None or light.type != "LIGHT":
        if light is not None:
            bpy.data.objects.remove(light, do_unlink=True)
        bpy.ops.object.light_add(type="SUN", location=(0, -10, 30))
        light = bpy.context.object
        light.name = "Light"

    bpy.context.scene.camera = camera
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
    print("Saved active camera/light in:", BLEND)
    print("Scene camera:", bpy.context.scene.camera.name)
    print("Light:", light.name, light.type)


if __name__ == "__main__":
    main()
