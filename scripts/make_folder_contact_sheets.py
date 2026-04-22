#!/usr/bin/env python3
"""Create contact sheets for all images in a folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def make_sheets(files: list[Path], out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    cols = 5
    rows = 5
    thumb_w = 280
    thumb_h = 205
    label_h = 42
    margin = 18
    tile_w = thumb_w
    tile_h = thumb_h + label_h
    page_size = cols * rows

    for page_idx in range(0, len(files), page_size):
        page_files = files[page_idx : page_idx + page_size]
        sheet_w = cols * tile_w + (cols + 1) * margin
        sheet_h = rows * tile_h + (rows + 1) * margin
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        for i, path in enumerate(page_files):
            row = i // cols
            col = i % cols
            x = margin + col * (tile_w + margin)
            y = margin + row * (tile_h + margin)

            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                thumb = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
                thumb.paste(img, ((thumb_w - img.width) // 2, (thumb_h - img.height) // 2))
                sheet.paste(thumb, (x, y))

            draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline=(160, 160, 160), width=1)
            draw.text((x, y + thumb_h + 6), path.name, fill=(0, 0, 0), font=font)

        page_no = page_idx // page_size + 1
        sheet.save(out_dir / f"{prefix}_{page_no:02d}.jpg", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="contact_sheet")
    args = parser.parse_args()

    files = image_files(args.folder)
    make_sheets(files, args.out_dir, args.prefix)
    print(f"Created contact sheets for {len(files)} images in {args.out_dir}")


if __name__ == "__main__":
    main()
