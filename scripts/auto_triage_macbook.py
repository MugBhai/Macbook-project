#!/usr/bin/env python3
"""
Auto-triage MacBook photos for the first GLACE-3D dataset pass.

This script is intentionally conservative:
- It never modifies the raw image folder.
- It copies images into candidate folders.
- It generates contact sheets for human review.

The auto labels are only a first pass. The final v1 dataset should still be
reviewed visually and copied into 05_final_keep_open_v1.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class ImageMetrics:
    path: Path
    valid: bool
    width: int = 0
    height: int = 0
    brightness: float = 0.0
    contrast: float = 0.0
    blur: float = 0.0
    label: str = ""
    reason: str = ""


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def reset_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def load_grayscale_for_metrics(path: Path) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size

        max_side = 1200
        scale = min(1.0, max_side / max(width, height))
        if scale < 1.0:
            img = img.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)

        gray = np.asarray(img.convert("L"), dtype=np.uint8)

    return gray, width, height


def measure_image(path: Path) -> ImageMetrics:
    try:
        gray, width, height = load_grayscale_for_metrics(path)
    except Exception as exc:  # corrupted or unreadable file
        return ImageMetrics(path=path, valid=False, label="reject", reason=f"unreadable: {exc}")

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return ImageMetrics(
        path=path,
        valid=True,
        width=width,
        height=height,
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        blur=float(lap.var()),
    )


def classify(metrics: list[ImageMetrics]) -> None:
    valid_blurs = np.array([m.blur for m in metrics if m.valid], dtype=np.float64)
    if len(valid_blurs) == 0:
        return

    blur_p10 = float(np.percentile(valid_blurs, 10))
    blur_p25 = float(np.percentile(valid_blurs, 25))

    for m in metrics:
        if not m.valid:
            continue

        min_side = min(m.width, m.height)

        if min_side < 900:
            m.label = "reject"
            m.reason = "low_resolution"
        elif m.brightness < 35:
            m.label = "reject"
            m.reason = "very_dark"
        elif m.brightness > 235:
            m.label = "reject"
            m.reason = "very_bright"
        elif m.blur <= blur_p10:
            m.label = "reject"
            m.reason = f"very_blurry_auto_p10({blur_p10:.1f})"
        elif m.brightness < 55:
            m.label = "holdout"
            m.reason = "dark_or_test_like"
        elif m.brightness > 215:
            m.label = "holdout"
            m.reason = "very_bright_candidate"
        elif m.blur <= blur_p25:
            m.label = "holdout"
            m.reason = f"soft_focus_auto_p25({blur_p25:.1f})"
        else:
            m.label = "keep"
            m.reason = "normal_exposure_and_sharpness"


def copy_candidates(metrics: list[ImageMetrics], folders: dict[str, Path]) -> None:
    for m in metrics:
        dst = folders[m.label] / m.path.name
        shutil.copy2(m.path, dst)


def save_csv(metrics: list[ImageMetrics], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "reason", "width", "height", "brightness", "contrast", "blur"])
        for m in metrics:
            writer.writerow(
                [
                    m.path.name,
                    m.label,
                    m.reason,
                    m.width,
                    m.height,
                    f"{m.brightness:.2f}",
                    f"{m.contrast:.2f}",
                    f"{m.blur:.2f}",
                ]
            )


def wrap_label(text: str, max_chars: int = 28) -> list[str]:
    parts = []
    current = ""
    for chunk in text.split():
        if len(current) + len(chunk) + 1 > max_chars:
            if current:
                parts.append(current)
            current = chunk
        else:
            current = f"{current} {chunk}".strip()
    if current:
        parts.append(current)
    return parts[:3]


def make_contact_sheets(metrics: list[ImageMetrics], out_dir: Path, label: str) -> None:
    selected = [m for m in metrics if m.label == label]
    if not selected:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    cols = 5
    rows = 5
    thumb_w = 260
    thumb_h = 190
    label_h = 58
    margin = 18
    tile_w = thumb_w
    tile_h = thumb_h + label_h
    page_size = cols * rows

    for page_idx in range(0, len(selected), page_size):
        page_items = selected[page_idx : page_idx + page_size]
        sheet_w = cols * tile_w + (cols + 1) * margin
        sheet_h = rows * tile_h + (rows + 1) * margin
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        for i, m in enumerate(page_items):
            row = i // cols
            col = i % cols
            x = margin + col * (tile_w + margin)
            y = margin + row * (tile_h + margin)

            with Image.open(m.path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                thumb = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
                tx = (thumb_w - img.width) // 2
                ty = (thumb_h - img.height) // 2
                thumb.paste(img, (tx, ty))
                sheet.paste(thumb, (x, y))

            draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline=(160, 160, 160), width=1)
            text = f"{m.path.name}  blur={m.blur:.0f}  bright={m.brightness:.0f}"
            for line_idx, line in enumerate(wrap_label(text)):
                draw.text((x, y + thumb_h + 5 + line_idx * 16), line, fill=(0, 0, 0), font=font)

        page_no = page_idx // page_size + 1
        out_path = out_dir / f"{label}_contact_sheet_{page_no:02d}.jpg"
        sheet.save(out_path, quality=92)


def write_summary(metrics: list[ImageMetrics], path: Path) -> None:
    counts = {
        "keep": sum(1 for m in metrics if m.label == "keep"),
        "holdout": sum(1 for m in metrics if m.label == "holdout"),
        "reject": sum(1 for m in metrics if m.label == "reject"),
    }

    lines = [
        "MacBook auto-triage summary",
        "===========================",
        "",
        f"Total images: {len(metrics)}",
        f"Keep candidates: {counts['keep']}",
        f"Holdout candidates: {counts['holdout']}",
        f"Reject candidates: {counts['reject']}",
        "",
        "Important:",
        "- These are candidate labels only.",
        "- Move only sharp open-laptop images into 05_final_keep_open_v1.",
        "- Closed, underside, dark-room, hands/feet-heavy, and reflection-heavy images should not enter v1.",
        "",
        "Next manual step:",
        "Review 04_review_contact_sheets and copy approved open-laptop images into 05_final_keep_open_v1.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--reset", action="store_true", help="Clear generated candidate folders before running.")
    args = parser.parse_args()

    root = args.root.resolve()
    raw_dir = root / "00_raw_all"
    folders = {
        "keep": root / "01_auto_keep_candidates",
        "holdout": root / "02_auto_holdout_candidates",
        "reject": root / "03_auto_reject_candidates",
    }
    sheet_dir = root / "04_review_contact_sheets"
    notes_dir = root / "06_notes"

    if args.reset:
        for folder in folders.values():
            reset_folder(folder)
        reset_folder(sheet_dir)
    else:
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        sheet_dir.mkdir(parents=True, exist_ok=True)

    files = image_files(raw_dir)
    metrics = [measure_image(path) for path in files]
    classify(metrics)
    copy_candidates(metrics, folders)
    save_csv(metrics, notes_dir / "macbook_auto_triage.csv")
    write_summary(metrics, notes_dir / "macbook_auto_triage_summary.txt")

    for label in ("keep", "holdout", "reject"):
        make_contact_sheets(metrics, sheet_dir, label)

    counts = {label: sum(1 for m in metrics if m.label == label) for label in ("keep", "holdout", "reject")}
    print(f"Total images: {len(metrics)}")
    print(f"Keep candidates: {counts['keep']}")
    print(f"Holdout candidates: {counts['holdout']}")
    print(f"Reject candidates: {counts['reject']}")
    print(f"CSV: {notes_dir / 'macbook_auto_triage.csv'}")
    print(f"Summary: {notes_dir / 'macbook_auto_triage_summary.txt'}")
    print(f"Contact sheets: {sheet_dir}")


if __name__ == "__main__":
    main()
