"""
Summarize MacBook test-set failures and create a quick visual contact sheet
for the weakest examples from the latest pose log.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


DEFAULT_POSE_LOG = Path("/home/user/glace-3d/eval/macbook_A_real_v1_pose.txt")
DEFAULT_TEST_LOG = Path("/home/user/glace-3d/eval/macbook_A_real_v1_test.txt")
TEST_RGB_DIR = Path("/home/user/Documents/data/GLACE/macbook_A_real/test/rgb")
OUT_DIR = Path("/home/user/Documents/macbook_project/08_test_analysis")


COLS = [
    "file",
    "qw",
    "qx",
    "qy",
    "qz",
    "tx",
    "ty",
    "tz",
    "rot_err_deg",
    "trans_err_cm",
    "inlier_count",
]


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def make_card(row: pd.Series, panel_size: tuple[int, int] = (320, 240)) -> Image.Image:
    image = Image.open(TEST_RGB_DIR / row["file"])
    panel = fit(image, panel_size)
    header_h = 70
    out = Image.new("RGB", (panel_size[0], panel_size[1] + header_h), (30, 30, 30))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), row["file"], fill=(255, 255, 255))
    draw.text(
        (8, 28),
        f"rot: {row['rot_err_deg']:.2f} deg | trans: {row['trans_err_cm']:.1f} cm",
        fill=(255, 210, 80),
    )
    draw.text((8, 48), f"inliers: {int(row['inlier_count'])}", fill=(120, 210, 255))
    out.paste(panel, (0, header_h))
    return out


def make_sheet(rows: pd.DataFrame, out_path: Path) -> None:
    cards = [make_card(row) for _, row in rows.iterrows()]
    if not cards:
        raise RuntimeError("No cards to render.")

    cols = 2
    gap = 12
    card_w, card_h = cards[0].size
    n_rows = (len(cards) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * card_w + (cols - 1) * gap, n_rows * card_h + (n_rows - 1) * gap),
        (20, 20, 20),
    )
    for idx, card in enumerate(cards):
        x = (idx % cols) * (card_w + gap)
        y = (idx // cols) * (card_h + gap)
        sheet.paste(card, (x, y))
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-log", type=Path, default=DEFAULT_POSE_LOG)
    parser.add_argument("--test-log", type=Path, default=DEFAULT_TEST_LOG)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.pose_log, sep=r"\s+", header=None, names=COLS)
    df["rank_score"] = df["trans_err_cm"] + 5.0 * df["rot_err_deg"]

    worst_trans = df.sort_values(["trans_err_cm", "rot_err_deg"], ascending=False).reset_index(drop=True)
    worst_rank = df.sort_values(["rank_score", "trans_err_cm"], ascending=False).reset_index(drop=True)

    worst_trans.head(args.top_k).to_csv(OUT_DIR / "worst_by_translation.csv", index=False)
    worst_rank.head(args.top_k).to_csv(OUT_DIR / "worst_by_combined_rank.csv", index=False)

    summary_lines = [
        "MacBook baseline test summary",
        "",
        f"Pose log: {args.pose_log}",
        f"Test log: {args.test_log}",
        "",
        "Worst by translation:",
    ]
    for _, row in worst_trans.head(args.top_k).iterrows():
        summary_lines.append(
            f"- {row['file']}: {row['trans_err_cm']:.1f} cm, {row['rot_err_deg']:.2f} deg, "
            f"{int(row['inlier_count'])} inliers"
        )

    summary_lines.append("")
    summary_lines.append("Worst by combined rank (trans + 5 * rot):")
    for _, row in worst_rank.head(args.top_k).iterrows():
        summary_lines.append(
            f"- {row['file']}: {row['trans_err_cm']:.1f} cm, {row['rot_err_deg']:.2f} deg, "
            f"score {row['rank_score']:.2f}"
        )

    (OUT_DIR / "summary.txt").write_text("\n".join(summary_lines) + "\n")

    make_sheet(worst_trans.head(args.top_k), OUT_DIR / "worst_translation_contact_sheet.jpg")
    make_sheet(worst_rank.head(args.top_k), OUT_DIR / "worst_combined_contact_sheet.jpg")

    print(OUT_DIR / "summary.txt")
    print((OUT_DIR / "summary.txt").read_text())


if __name__ == "__main__":
    main()
