#!/usr/bin/env python3
"""
Render object-centric alignment probe overlays for a set of candidate T_sfm_cad
matrices using a neutralized MacBook blend and a fixed anchor-image set.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


PROJECT_ROOT = Path("/home/user/Documents/macbook_project")
VALIDATION_ROOT = PROJECT_ROOT / "07_alignment_validation"
PROBE_ASSETS = VALIDATION_ROOT / "probe_assets"
NEUTRAL_BLEND = PROBE_ASSETS / "MacBook_A_neutral_probe.blend"
DEFAULT_ANCHORS = PROBE_ASSETS / "object_anchor_images.txt"
CANDIDATE_DIR = VALIDATION_ROOT / "refinement_candidates"

THREED_LOC_RENDER = Path("/home/user/3d-localization/src/blender/render_query.py")
CONDA_HOOK = "/home/user/anaconda3/etc/profile.d/conda.sh"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, default=CANDIDATE_DIR)
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of candidates")
    parser.add_argument("--names", nargs="*", default=None, help="Optional candidate suffixes, e.g. active tx_m2 yaw_p4")
    args = parser.parse_args()

    if not NEUTRAL_BLEND.exists():
        raise FileNotFoundError(NEUTRAL_BLEND)
    if not args.anchors.exists():
        raise FileNotFoundError(args.anchors)
    if not args.candidate_dir.exists():
        raise FileNotFoundError(args.candidate_dir)

    candidate_paths = sorted(args.candidate_dir.glob("T_sfm_cad_*.txt"))
    if args.names:
        wanted = {f"T_sfm_cad_{name}.txt" for name in args.names}
        candidate_paths = [p for p in candidate_paths if p.name in wanted]
    if args.limit > 0:
        candidate_paths = candidate_paths[: args.limit]

    for matrix_path in candidate_paths:
        tag = matrix_path.stem.replace("T_sfm_cad_", "refine_")
        run_dir = VALIDATION_ROOT / tag
        queries = run_dir / "queries_verify.txt"
        poses = run_dir / "cad_cam_poses_verify.txt"
        renders = run_dir / "renders"

        print(f"\n=== Preparing {tag} ===")
        run(
            [
                "bash",
                "-lc",
                (
                    f"source {CONDA_HOOK} && conda activate prashsynenv && "
                    f"python3 {PROJECT_ROOT / 'scripts' / 'prepare_macbook_local_alignment_check.py'} "
                    f"--matrix {matrix_path} "
                    f"--tag {tag} "
                    f"--selected-file {args.anchors}"
                ),
            ]
        )

        print(f"=== Rendering {tag} ===")
        run(
            [
                "blender",
                "--background",
                "--python",
                str(THREED_LOC_RENDER),
                "--",
                "--blend_file",
                str(NEUTRAL_BLEND),
                "--target_name",
                "Model",
                "--render_dir",
                str(renders),
                "--intrinsics_file",
                str(queries),
                "--poses_file",
                str(poses),
            ]
        )

        print(f"=== Making overlays {tag} ===")
        run(
            [
                "python3",
                str(PROJECT_ROOT / "scripts" / "make_local_alignment_overlays.py"),
                "--tag",
                tag,
            ]
        )


if __name__ == "__main__":
    main()
