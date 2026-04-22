#!/usr/bin/env python3
"""
Visualize baseline MacBook pose-estimation errors.

Creates:
- translation histogram
- rotation histogram
- sorted error curves
- translation-vs-rotation scatter
- small text summary with percentiles and worst cases
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_POSE_LOG = Path("/home/user/glace-3d/eval/macbook_A_real_v1_pose.txt")
DEFAULT_TEST_LOG = Path("/home/user/glace-3d/eval/macbook_A_real_v1_test.txt")
DEFAULT_OUT_DIR = Path("/home/user/Documents/macbook_project/09_error_visualization")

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


def add_value_labels(ax, values: list[float], fmt: str, color: str = "#222222") -> None:
    for idx, value in enumerate(values):
        ax.text(idx, value, fmt.format(value), ha="center", va="bottom", fontsize=8, color=color)


def write_summary(df: pd.DataFrame, test_log: Path, out_path: Path) -> None:
    rot = df["rot_err_deg"]
    trans = df["trans_err_cm"]

    worst_trans = df.sort_values(["trans_err_cm", "rot_err_deg"], ascending=False).head(5)
    worst_rot = df.sort_values(["rot_err_deg", "trans_err_cm"], ascending=False).head(5)

    test_summary = test_log.read_text().strip() if test_log.exists() else "(missing)"

    lines = [
        "MacBook baseline error visualization summary",
        "",
        f"Pose log : {DEFAULT_POSE_LOG}",
        f"Test log : {test_log}",
        "",
        f"Samples  : {len(df)}",
        f"Median translation: {trans.median():.2f} cm",
        f"Median rotation   : {rot.median():.2f} deg",
        f"Mean translation  : {trans.mean():.2f} cm",
        f"Mean rotation     : {rot.mean():.2f} deg",
        "",
        "Translation percentiles (cm):",
        f"  p25={trans.quantile(0.25):.2f}, p50={trans.quantile(0.50):.2f}, "
        f"p75={trans.quantile(0.75):.2f}, p90={trans.quantile(0.90):.2f}, p95={trans.quantile(0.95):.2f}",
        "Rotation percentiles (deg):",
        f"  p25={rot.quantile(0.25):.2f}, p50={rot.quantile(0.50):.2f}, "
        f"p75={rot.quantile(0.75):.2f}, p90={rot.quantile(0.90):.2f}, p95={rot.quantile(0.95):.2f}",
        "",
        "Worst 5 by translation:",
    ]

    for _, row in worst_trans.iterrows():
        lines.append(
            f"  - {row['file']}: {row['trans_err_cm']:.2f} cm, {row['rot_err_deg']:.2f} deg, "
            f"inliers={int(row['inlier_count'])}"
        )

    lines.append("")
    lines.append("Worst 5 by rotation:")
    for _, row in worst_rot.iterrows():
        lines.append(
            f"  - {row['file']}: {row['rot_err_deg']:.2f} deg, {row['trans_err_cm']:.2f} cm, "
            f"inliers={int(row['inlier_count'])}"
        )

    lines.append("")
    lines.append("Raw test summary file:")
    lines.append(f"  {test_summary}")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-log", type=Path, default=DEFAULT_POSE_LOG)
    parser.add_argument("--test-log", type=Path, default=DEFAULT_TEST_LOG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.pose_log, sep=r"\s+", header=None, names=COLS)
    df["sample_idx"] = range(1, len(df) + 1)

    df.sort_values("trans_err_cm", ascending=False).to_csv(
        args.out_dir / "errors_sorted_by_translation.csv", index=False
    )
    df.sort_values("rot_err_deg", ascending=False).to_csv(
        args.out_dir / "errors_sorted_by_rotation.csv", index=False
    )

    trans_sorted = df.sort_values("trans_err_cm").reset_index(drop=True)
    rot_sorted = df.sort_values("rot_err_deg").reset_index(drop=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Translation histogram
    axes[0, 0].hist(df["trans_err_cm"], bins=10, color="#4C78A8", edgecolor="white")
    axes[0, 0].axvline(df["trans_err_cm"].median(), color="#D62728", linestyle="--", linewidth=2)
    axes[0, 0].set_title("Translation Error Distribution")
    axes[0, 0].set_xlabel("Translation Error (cm)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].text(
        0.98,
        0.92,
        f"median = {df['trans_err_cm'].median():.2f} cm",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
    )

    # Rotation histogram
    axes[0, 1].hist(df["rot_err_deg"], bins=10, color="#72B7B2", edgecolor="white")
    axes[0, 1].axvline(df["rot_err_deg"].median(), color="#D62728", linestyle="--", linewidth=2)
    axes[0, 1].set_title("Rotation Error Distribution")
    axes[0, 1].set_xlabel("Rotation Error (deg)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].text(
        0.98,
        0.92,
        f"median = {df['rot_err_deg'].median():.2f} deg",
        transform=axes[0, 1].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
    )

    # Sorted error curves
    axes[1, 0].plot(
        range(1, len(trans_sorted) + 1),
        trans_sorted["trans_err_cm"],
        marker="o",
        color="#4C78A8",
        label="Translation (cm)",
    )
    axes[1, 0].plot(
        range(1, len(rot_sorted) + 1),
        rot_sorted["rot_err_deg"],
        marker="s",
        color="#F58518",
        label="Rotation (deg)",
    )
    axes[1, 0].set_title("Sorted Error Curves")
    axes[1, 0].set_xlabel("Sorted Sample Rank")
    axes[1, 0].set_ylabel("Error")
    axes[1, 0].legend()

    # Scatter plot
    scatter = axes[1, 1].scatter(
        df["trans_err_cm"],
        df["rot_err_deg"],
        c=df["inlier_count"],
        cmap="viridis",
        s=70,
        edgecolors="black",
        linewidths=0.4,
    )
    axes[1, 1].set_title("Translation vs Rotation Error")
    axes[1, 1].set_xlabel("Translation Error (cm)")
    axes[1, 1].set_ylabel("Rotation Error (deg)")
    cbar = fig.colorbar(scatter, ax=axes[1, 1])
    cbar.set_label("Inlier Count")

    for _, row in df.nlargest(4, "trans_err_cm").iterrows():
        axes[1, 1].annotate(
            row["file"].replace(".jpg", ""),
            (row["trans_err_cm"], row["rot_err_deg"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
        )

    fig.suptitle("MacBook Baseline Pose Error Visualization", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out_dir / "baseline_error_overview.png", dpi=180)
    plt.close(fig)

    # Compact bar charts for top translation and rotation failures
    worst_trans = df.nlargest(5, "trans_err_cm").copy()
    worst_rot = df.nlargest(5, "rot_err_deg").copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(worst_trans["file"].str.replace(".jpg", "", regex=False), worst_trans["trans_err_cm"], color="#E45756")
    axes[0].set_title("Top 5 Translation Errors")
    axes[0].set_ylabel("Translation Error (cm)")
    axes[0].tick_params(axis="x", rotation=35, labelsize=8)
    add_value_labels(axes[0], worst_trans["trans_err_cm"].tolist(), "{:.1f}")

    axes[1].bar(worst_rot["file"].str.replace(".jpg", "", regex=False), worst_rot["rot_err_deg"], color="#54A24B")
    axes[1].set_title("Top 5 Rotation Errors")
    axes[1].set_ylabel("Rotation Error (deg)")
    axes[1].tick_params(axis="x", rotation=35, labelsize=8)
    add_value_labels(axes[1], worst_rot["rot_err_deg"].tolist(), "{:.1f}")

    fig.tight_layout()
    fig.savefig(args.out_dir / "baseline_top_failures.png", dpi=180)
    plt.close(fig)

    write_summary(df, args.test_log, args.out_dir / "summary.txt")

    print(args.out_dir / "baseline_error_overview.png")
    print(args.out_dir / "baseline_top_failures.png")
    print(args.out_dir / "summary.txt")


if __name__ == "__main__":
    main()
