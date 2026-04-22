#!/usr/bin/env python3
"""
Run an object-centric COLMAP reconstruction for the MacBook scene using
silhouette masks derived from the GT renders.

This writes to /tmp by default so the existing reconstruction stays untouched.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path("/home/user/Documents/macbook_project")
THREED_LOC_SRC = Path("/home/user/3d-localization/src")
if str(THREED_LOC_SRC) not in sys.path:
    sys.path.insert(0, str(THREED_LOC_SRC))

from colmap_model import ColmapModelReader  # noqa: E402


IMAGES_DIR = Path("/home/user/Documents/data/models/MacBook/Reference/dense/images")
CURRENT_MODEL = Path("/home/user/Documents/data/models/MacBook/Reference/dense/sparse/0")
DEFAULT_MASK_DIR = Path("/tmp/macbook_masked_alignment/masks")
DEFAULT_WORK_ROOT = Path("/tmp/macbook_masked_alignment/reconstruction_v1")


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument("--current-model", type=Path, default=CURRENT_MODEL)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--overlap", type=int, default=40)
    parser.add_argument("--mapper-threads", type=int, default=8)
    parser.add_argument("--matcher", choices=["sequential", "exhaustive"], default="exhaustive")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and args.work_root.exists():
        shutil.rmtree(args.work_root)
    args.work_root.mkdir(parents=True, exist_ok=True)

    db_path = args.work_root / "database.db"
    sparse_root = args.work_root / "sparse"
    sparse_model = sparse_root / "0"
    sparse_root.mkdir(parents=True, exist_ok=True)

    reader = ColmapModelReader(args.current_model)
    sample_name = reader.get_all_image_names()[0]
    sample_id = reader.get_query_image_id(sample_name)
    camera_model, _w, _h, params = reader.get_query_intrinsics(sample_id)
    camera_params = ",".join(map(str, params.tolist()))

    run(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(args.images_dir),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            camera_model,
            "--ImageReader.camera_params",
            camera_params,
            "--ImageReader.mask_path",
            str(args.mask_dir),
            "--SiftExtraction.use_gpu",
            "0",
        ]
    )

    if args.matcher == "sequential":
        run(
            [
                "colmap",
                "sequential_matcher",
                "--database_path",
                str(db_path),
                "--SiftMatching.use_gpu",
                "0",
                "--SequentialMatching.overlap",
                str(args.overlap),
                "--SequentialMatching.quadratic_overlap",
                "1",
            ]
        )
    else:
        run(
            [
                "colmap",
                "exhaustive_matcher",
                "--database_path",
                str(db_path),
                "--SiftMatching.use_gpu",
                "0",
            ]
        )

    run(
        [
            "colmap",
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(args.images_dir),
            "--output_path",
            str(sparse_root),
            "--Mapper.num_threads",
            str(args.mapper_threads),
        ]
    )

    if not sparse_model.exists():
        raise RuntimeError(f"No sparse model found at {sparse_model}")

    ply_path = args.work_root / "masked_sparse.ply"
    nvm_path = args.work_root / "masked_reconstruction.nvm"

    run(
        [
            "colmap",
            "model_converter",
            "--input_path",
            str(sparse_model),
            "--output_path",
            str(ply_path),
            "--output_type",
            "PLY",
        ]
    )
    run(
        [
            "colmap",
            "model_converter",
            "--input_path",
            str(sparse_model),
            "--output_path",
            str(nvm_path),
            "--output_type",
            "NVM",
        ]
    )

    masked_reader = ColmapModelReader(sparse_model)
    print(f"Masked reconstruction images: {len(masked_reader.get_all_image_names())}")
    print(f"Workspace: {args.work_root}")
    print(f"Model: {sparse_model}")
    print(f"PLY: {ply_path}")
    print(f"NVM: {nvm_path}")


if __name__ == "__main__":
    main()
