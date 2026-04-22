#!/usr/bin/env python3
"""
Run a small night-image benchmark by registering a batch of dark holdout/reject
images into the existing MacBook COLMAP scene and comparing GT vs prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REGISTER_SCRIPT = SCRIPT_DIR / "register_and_compare_macbook_night_image.py"

DEFAULT_IMAGES = [
    Path("/home/user/Documents/macbook_project/02_auto_holdout_candidates/IMG20260410165447.jpg"),
    Path("/home/user/Documents/macbook_project/02_auto_holdout_candidates/IMG20260410165454.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165443.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165450.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165458.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165510.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165513.jpg"),
    Path("/home/user/Documents/macbook_project/03_auto_reject_candidates/IMG20260410165518.jpg"),
]

DEFAULT_OUT_DIR = Path("/home/user/Documents/macbook_project/10_night_benchmark")
GLACE_ENV_HOOK = "/home/user/anaconda3/etc/profile.d/conda.sh"


def run_one(image_path: Path, out_dir: Path, overlap: int) -> dict:
    json_out = out_dir / "json" / f"{image_path.stem}.json"
    temp_root = Path("/tmp") / f"macbook_night_{image_path.stem}"
    cmd = [
        "bash",
        "-lc",
        (
            f"source {GLACE_ENV_HOOK} && conda activate prashglace3d && "
            f"export MPLCONFIGDIR=/tmp/mpl && "
            f"python3 {REGISTER_SCRIPT} "
            f"--image {image_path} "
            f"--temp-root {temp_root} "
            f"--sequential-overlap {overlap} "
            f"--json-out {json_out}"
        ),
    ]
    completed = subprocess.run(cmd, check=False)
    if not json_out.exists():
        return {
            "image": image_path.name,
            "registered": False,
            "subprocess_returncode": completed.returncode,
            "rotation_error_deg": None,
            "translation_error_cm": None,
        }

    payload = json.loads(json_out.read_text())
    payload["subprocess_returncode"] = completed.returncode
    return payload


def write_summary(results: list[dict], out_dir: Path) -> None:
    csv_path = out_dir / "night_benchmark_results.csv"
    fields = [
        "image",
        "registered",
        "rotation_error_deg",
        "translation_error_cm",
        "registered_images",
        "subprocess_returncode",
        "temp_root",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k) for k in fields})

    registered = [r for r in results if r.get("registered")]
    rot_vals = [float(r["rotation_error_deg"]) for r in registered]
    trans_vals = [float(r["translation_error_cm"]) for r in registered]

    lines = []
    lines.append("MacBook Night Benchmark")
    lines.append("")
    lines.append(f"Total images attempted: {len(results)}")
    lines.append(f"Successfully registered: {len(registered)}")
    lines.append(f"Failed to register: {len(results) - len(registered)}")
    lines.append("")
    if registered:
        lines.append("Registered-image error summary:")
        lines.append(f"  Median rotation error: {statistics.median(rot_vals):.3f} deg")
        lines.append(f"  Median translation error: {statistics.median(trans_vals):.3f} cm")
        lines.append(f"  Mean rotation error: {statistics.mean(rot_vals):.3f} deg")
        lines.append(f"  Mean translation error: {statistics.mean(trans_vals):.3f} cm")
        lines.append("")
        best = min(registered, key=lambda r: float(r["translation_error_cm"]))
        worst = max(registered, key=lambda r: float(r["translation_error_cm"]))
        lines.append(
            f"Best translation case: {best['image']} "
            f"({float(best['translation_error_cm']):.3f} cm, {float(best['rotation_error_deg']):.3f} deg)"
        )
        lines.append(
            f"Worst translation case: {worst['image']} "
            f"({float(worst['translation_error_cm']):.3f} cm, {float(worst['rotation_error_deg']):.3f} deg)"
        )
    else:
        lines.append("No night images registered successfully.")
    lines.append("")
    lines.append("Per-image status:")
    for row in results:
        if row.get("registered"):
            lines.append(
                f"  [OK] {row['image']}: "
                f"{float(row['translation_error_cm']):.3f} cm, "
                f"{float(row['rotation_error_deg']):.3f} deg"
            )
        else:
            lines.append(f"  [FAIL] {row['image']}")

    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sequential-overlap", type=int, default=120)
    parser.add_argument("images", nargs="*", type=Path, default=DEFAULT_IMAGES)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "json").mkdir(parents=True, exist_ok=True)

    results = []
    for image_path in args.images:
        print(f"\n=== Benchmarking {image_path.name} ===")
        results.append(run_one(image_path, args.out_dir, args.sequential_overlap))

    write_summary(results, args.out_dir)
    print(f"\nSaved benchmark results to: {args.out_dir}")


if __name__ == "__main__":
    main()
