"""
Create overlay contact sheets for the full MacBook GT render set.

Each row is:
  real image | CAD render | 50/50 overlay

The script writes multiple contact sheets so image files stay easy to open.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


QUERY_IMAGES = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/query/images")
GT_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth")
RENDER_IMAGES = GT_DIR / "renders" / "images"
ALL_NAMES = GT_DIR / "all_registered_images.txt"

OUT_DIR = Path("/home/user/Documents/macbook_project/04_review_contact_sheets/full_gt_overlays")

PANEL_SIZE = (320, 240)
ROWS_PER_SHEET = 20


def render_path_for(name: str) -> Path:
    stem = Path(name).stem
    candidates = [
        RENDER_IMAGES / f"query_{stem}.png",
        RENDER_IMAGES / f"query_{name}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(RENDER_IMAGES.glob(f"query_{stem}*.png"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No render found for {name}")


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_row(name: str) -> Image.Image:
    real = fit(Image.open(QUERY_IMAGES / name), PANEL_SIZE)
    render = fit(Image.open(render_path_for(name)), PANEL_SIZE)
    overlay = Image.blend(real, render, 0.5)

    header_h = 34
    row = Image.new("RGB", (PANEL_SIZE[0] * 3, PANEL_SIZE[1] + header_h), (28, 28, 28))
    draw = ImageDraw.Draw(row)
    draw.text((8, 8), name, fill=(255, 255, 255))
    draw.text((PANEL_SIZE[0] + 8, 8), "CAD render", fill=(95, 200, 255))
    draw.text((PANEL_SIZE[0] * 2 + 8, 8), "50/50 overlay", fill=(255, 210, 80))
    row.paste(real, (0, header_h))
    row.paste(render, (PANEL_SIZE[0], header_h))
    row.paste(overlay, (PANEL_SIZE[0] * 2, header_h))
    return row


def save_sheet(rows: list[Image.Image], sheet_idx: int) -> Path:
    gap = 8
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (width, height), (18, 18, 18))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + gap
    out = OUT_DIR / f"full_gt_overlay_sheet_{sheet_idx:02d}.jpg"
    sheet.save(out, quality=92)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = [line.strip() for line in ALL_NAMES.read_text().splitlines() if line.strip()]

    created = []
    for start in range(0, len(names), ROWS_PER_SHEET):
        chunk = names[start : start + ROWS_PER_SHEET]
        rows = [make_row(name) for name in chunk]
        created.append(save_sheet(rows, len(created)))

    print("Created sheets:", len(created))
    for path in created:
        print(path)


if __name__ == "__main__":
    main()
