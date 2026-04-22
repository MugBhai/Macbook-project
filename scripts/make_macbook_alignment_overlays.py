"""
Create overlay/contact-sheet images for MacBook GT render verification.

For each selected real image, this makes a triptych:
  real image | CAD render | 50/50 overlay
and then a single contact sheet of all triptychs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


QUERY_IMAGES = Path("/home/user/Documents/data/evaluation/MacBook A/inputs/query/images")
GT_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth")

OUT_BASE = Path("/home/user/Documents/macbook_project/04_review_contact_sheets")


def render_path_for(name: str, render_images: Path) -> Path:
    stem = Path(name).stem
    candidates = [
        render_images / f"query_{stem}.png",
        render_images / f"query_{name}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(render_images.glob(f"query_{stem}*.png"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No render found for {name} in {render_images}")


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_triptych(name: str, render_images: Path, panel_size: tuple[int, int] = (360, 270)) -> Image.Image:
    real = Image.open(QUERY_IMAGES / name).convert("RGB")
    render = Image.open(render_path_for(name, render_images)).convert("RGB")

    real_panel = fit(real, panel_size)
    render_panel = fit(render, panel_size)
    overlay_panel = Image.blend(real_panel, render_panel, 0.5)

    header_h = 40
    out = Image.new("RGB", (panel_size[0] * 3, panel_size[1] + header_h), (30, 30, 30))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), name, fill=(255, 255, 255))
    draw.text((panel_size[0] + 8, 8), "CAD render", fill=(95, 200, 255))
    draw.text((panel_size[0] * 2 + 8, 8), "50/50 overlay", fill=(255, 210, 80))
    out.paste(real_panel, (0, header_h))
    out.paste(render_panel, (panel_size[0], header_h))
    out.paste(overlay_panel, (panel_size[0] * 2, header_h))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    suffix = f"_{args.suffix}" if args.suffix else ""
    render_images = GT_DIR / f"renders_verify{suffix}" / "images"
    selected = GT_DIR / f"selected_verify_images{suffix}.txt"
    out_dir = OUT_BASE / f"alignment_overlays{suffix}"
    contact = out_dir / f"alignment_overlay_contact_sheet{suffix}.jpg"

    out_dir.mkdir(parents=True, exist_ok=True)
    names = [line.strip() for line in selected.read_text().splitlines() if line.strip()]
    triptychs = []
    for i, name in enumerate(names):
        triptych = make_triptych(name, render_images)
        out_path = out_dir / f"{i:02d}_{Path(name).stem}_overlay.jpg"
        triptych.save(out_path, quality=92)
        triptychs.append(triptych)

    if not triptychs:
        raise RuntimeError("No overlays created.")

    gap = 12
    width = max(t.width for t in triptychs)
    height = sum(t.height for t in triptychs) + gap * (len(triptychs) - 1)
    sheet = Image.new("RGB", (width, height), (20, 20, 20))
    y = 0
    for triptych in triptychs:
        sheet.paste(triptych, (0, y))
        y += triptych.height + gap
    sheet.save(contact, quality=92)
    print("Created overlays:", len(triptychs))
    print("Contact sheet:", contact)


if __name__ == "__main__":
    main()
