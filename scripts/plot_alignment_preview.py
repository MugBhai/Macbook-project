"""
Create a 3-view CAD/SfM alignment preview image.

This helps verify T_sfm_cad visually without needing Open3D/CloudCompare.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


THREED_LOC_SRC = Path("/home/user/3d-localization/src")
sys.path.insert(0, str(THREED_LOC_SRC))

from colmap.read_write_model import read_model  # noqa: E402


CAD_PLY = Path("/home/user/Documents/data/models/MacBook/A/macbook_cad_model.ply")
COLMAP_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
MATRIX = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/T_sfm_cad_initial.txt")
OUT = Path("/home/user/Documents/macbook_project/04_review_contact_sheets/alignment_initial_preview.png")


def read_binary_ply_vertices(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        vertex_count = None
        properties: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("PLY header ended unexpectedly.")
            text = line.decode("ascii").strip()
            if text.startswith("element vertex"):
                vertex_count = int(text.split()[-1])
                in_vertex = True
            elif text.startswith("element ") and not text.startswith("element vertex"):
                in_vertex = False
            elif text.startswith("property") and in_vertex:
                parts = text.split()
                properties.append((parts[1], parts[2]))
            elif text == "end_header":
                break

        if vertex_count is None:
            raise RuntimeError("No vertex count found in PLY.")

        fmt_map = {
            "float": "f",
            "double": "d",
            "uchar": "B",
            "uint8": "B",
            "char": "b",
            "int": "i",
            "uint": "I",
        }
        fmt = "<" + "".join(fmt_map[t] for t, _ in properties)
        stride = struct.calcsize(fmt)
        xyz_indices = [i for i, (_, name) in enumerate(properties) if name in {"x", "y", "z"}]
        verts = np.empty((vertex_count, 3), dtype=np.float64)
        for i in range(vertex_count):
            values = struct.unpack(fmt, f.read(stride))
            verts[i] = [values[j] for j in xyz_indices]
        return verts


def read_sfm_points() -> np.ndarray:
    _, _, points3d = read_model(str(COLMAP_MODEL), ext=".bin")
    return np.asarray([p.xyz for p in points3d.values()], dtype=np.float64)


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homog = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (matrix @ homog.T).T[:, :3]


def sample(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) <= n:
        return points
    idx = np.linspace(0, len(points) - 1, n).astype(int)
    return points[idx]


def draw_projection(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    sfm: np.ndarray,
    cad: np.ndarray,
    dims: tuple[int, int],
) -> None:
    x0, y0, x1, y1 = box
    margin = 24
    w, h = x1 - x0, y1 - y0
    all2 = np.vstack([sfm[:, dims], cad[:, dims]])
    lo = np.percentile(all2, 1, axis=0)
    hi = np.percentile(all2, 99, axis=0)
    pad = (hi - lo) * 0.08 + 1e-6
    lo -= pad
    hi += pad

    def to_px(points2: np.ndarray) -> np.ndarray:
        xy = (points2 - lo) / (hi - lo)
        px = x0 + margin + xy[:, 0] * (w - 2 * margin)
        py = y1 - margin - xy[:, 1] * (h - 2 * margin)
        return np.stack([px, py], axis=1).astype(int)

    draw.rectangle(box, outline=(80, 80, 80), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(230, 230, 230))

    for x, y in to_px(sample(sfm, 9000)[:, dims]):
        draw.point((int(x), int(y)), fill=(90, 90, 90))

    for x, y in to_px(sample(cad, 15000)[:, dims]):
        draw.point((int(x), int(y)), fill=(70, 180, 255))


def main() -> None:
    sfm = read_sfm_points()
    cad = read_binary_ply_vertices(CAD_PLY)
    matrix = np.loadtxt(MATRIX)
    cad_t = transform_points(cad, matrix)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1800, 650), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    draw.text((20, 18), "Alignment preview: gray=SfM points, blue=CAD transformed by T_sfm_cad_initial", fill=(240, 240, 240))

    draw_projection(draw, (20, 60, 590, 630), "XY top view", sfm, cad_t, (0, 1))
    draw_projection(draw, (615, 60, 1185, 630), "XZ front view", sfm, cad_t, (0, 2))
    draw_projection(draw, (1210, 60, 1780, 630), "YZ side view", sfm, cad_t, (1, 2))

    img.save(OUT)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
