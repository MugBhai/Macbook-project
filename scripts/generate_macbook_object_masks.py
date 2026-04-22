#!/usr/bin/env python3
"""
Generate per-image COLMAP masks for the MacBook images from the existing GT
render depth maps.

The masks use the current alignment only as a silhouette prior. We dilate the
object mask generously so small alignment errors do not clip valid laptop
pixels. The goal is to suppress room/floor features, not to get a razor-thin
matte.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGES_DIR = Path("/home/user/Documents/data/models/MacBook/Reference/dense/images")
RENDER_IMAGE_DIR = Path("/home/user/Documents/data/evaluation/MacBook A/ground truth/renders/images")
OUT_DIR = Path("/tmp/macbook_masked_alignment/masks")
SAMPLES_DIR = Path("/home/user/Documents/macbook_project/07_alignment_validation/mask_samples")


def read_render_silhouette(path: Path, threshold: float) -> np.ndarray:
    image = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    bg = image[0, 0].astype(np.float32)
    dist = np.sqrt(np.sum((image - bg) ** 2, axis=2))
    mask = dist > threshold
    return mask.astype(np.uint8) * 255


def refine_mask(mask_u8: np.ndarray, dilate_px: int, close_px: int) -> np.ndarray:
    mask = mask_u8.copy()
    if close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        mask = cv2.dilate(mask, k, iterations=1)
    return mask


def bbox_context_mask(
    silhouette: np.ndarray,
    scale_x: float,
    scale_up: float,
    scale_down: float,
) -> np.ndarray:
    ys, xs = np.where(silhouette > 0)
    if len(xs) == 0:
        return silhouette
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    w = x1 - x0 + 1
    h = y1 - y0 + 1

    pad_x = int(round((scale_x - 1.0) * w / 2.0))
    pad_up = int(round(scale_up * h))
    pad_down = int(round(scale_down * h))

    x0 = max(0, x0 - pad_x)
    x1 = min(silhouette.shape[1] - 1, x1 + pad_x)
    y0 = max(0, y0 - pad_up)
    y1 = min(silhouette.shape[0] - 1, y1 + pad_down)

    out = np.zeros_like(silhouette)
    out[y0 : y1 + 1, x0 : x1 + 1] = 255
    return out


def save_sample_overlay(image_path: Path, mask: np.ndarray, out_path: Path) -> None:
    image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = image.copy()
    red = np.zeros_like(image)
    red[..., 0] = 255
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.35
    overlay = (overlay.astype(np.float32) * (1.0 - alpha) + red.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    canvas = Image.new("RGB", (image.shape[1] * 2, image.shape[0]), (32, 32, 32))
    canvas.paste(Image.fromarray(image), (0, 0))
    canvas.paste(Image.fromarray(overlay), (image.shape[1], 0))
    canvas.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument("--render-dir", type=Path, default=RENDER_IMAGE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--rgb-threshold", type=float, default=6.0)
    parser.add_argument("--dilate-px", type=int, default=31)
    parser.add_argument("--close-px", type=int, default=11)
    parser.add_argument("--mode", choices=["silhouette", "bbox"], default="silhouette")
    parser.add_argument("--bbox-scale-x", type=float, default=2.6)
    parser.add_argument("--bbox-scale-up", type=float, default=0.9)
    parser.add_argument("--bbox-scale-down", type=float, default=1.8)
    parser.add_argument("--max-samples", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.sample_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in args.images_dir.iterdir() if p.is_file())
    written = 0
    samples_written = 0

    for image_path in image_paths:
        stem = image_path.stem
        render_path = args.render_dir / f"query_{stem}.png"
        if not render_path.exists():
            continue

        mask = read_render_silhouette(render_path, threshold=args.rgb_threshold)
        mask = refine_mask(mask, dilate_px=args.dilate_px, close_px=args.close_px)
        if args.mode == "bbox":
            mask = bbox_context_mask(
                mask,
                scale_x=args.bbox_scale_x,
                scale_up=args.bbox_scale_up,
                scale_down=args.bbox_scale_down,
            )

        out_path = args.out_dir / f"{image_path.name}.png"
        Image.fromarray(mask, mode="L").save(out_path)
        written += 1

        if samples_written < args.max_samples:
            save_sample_overlay(
                image_path=image_path,
                mask=mask,
                out_path=args.sample_dir / f"{image_path.stem}_mask_overlay.jpg",
            )
            samples_written += 1

    print(f"Wrote {written} masks to {args.out_dir}")
    print(f"Sample overlays: {args.sample_dir}")


if __name__ == "__main__":
    main()
