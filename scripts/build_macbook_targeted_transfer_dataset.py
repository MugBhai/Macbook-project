#!/usr/bin/env python3
"""
Build a self-paired transfer-learning dataset from the targeted hard-view
synthetic renders.

The transfer trainer expects a real/fake paired layout. For these extra hard
views we do not have matching real photos, so we duplicate the synthetic image
on both sides. This lets us inject viewpoint-specific geometry without changing
the existing clean paired train/val datasets.
"""

from pathlib import Path
import shutil


TARGETED_SYNTH = Path("/home/user/Documents/data/GLACE/macbook_A_synth_targeted_v1/train")
OUT = Path("/home/user/Documents/data/GLACE/macbook_A_transfer_targeted_v1")

SUBDIRS = {
    "rgb": ("rgb real", "rgb fake"),
    "poses": ("poses",),
    "calibration": ("calibration",),
    "depth": ("depth fake",),
}


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_empty_dir(OUT)
    for names in SUBDIRS.values():
        for name in names:
            (OUT / name).mkdir(parents=True, exist_ok=True)

    copied = 0
    for image_path in sorted((TARGETED_SYNTH / "rgb").glob("*")):
        stem = image_path.stem

        shutil.copy2(image_path, OUT / "rgb real" / image_path.name)
        shutil.copy2(image_path, OUT / "rgb fake" / image_path.name)
        shutil.copy2(TARGETED_SYNTH / "poses" / f"{stem}.txt", OUT / "poses" / f"{stem}.txt")
        shutil.copy2(
            TARGETED_SYNTH / "calibration" / f"{stem}.txt",
            OUT / "calibration" / f"{stem}.txt",
        )
        shutil.copy2(TARGETED_SYNTH / "depth" / f"{stem}.npy", OUT / "depth fake" / f"{stem}.npy")
        copied += 1

    print(f"Built targeted transfer dataset with {copied} samples")
    for subdir in ("rgb real", "rgb fake", "poses", "calibration", "depth fake"):
        count = len(list((OUT / subdir).glob("*")))
        print(f"  {subdir:12}: {count}")


if __name__ == "__main__":
    main()
