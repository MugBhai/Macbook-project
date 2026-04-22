"""
Build an augmented MacBook synthetic GLACE dataset by merging the broad synth set
with the new targeted hard-view renders.
"""

from pathlib import Path
import shutil


BASE = Path("/home/user/Documents/data/GLACE/macbook_A_synth/train")
TARGETED = Path("/home/user/Documents/data/GLACE/macbook_A_synth_targeted_v1/train")
OUT = Path("/home/user/Documents/data/GLACE/macbook_A_synth_augmented_v1")

SUBDIRS = ("rgb", "calibration", "poses", "depth")


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_tree(src_root: Path, dst_root: Path) -> int:
    copied = 0
    for subdir in SUBDIRS:
        src = src_root / subdir
        dst = dst_root / "train" / subdir
        dst.mkdir(parents=True, exist_ok=True)
        for path in sorted(src.glob("*")):
            target = dst / path.name
            if target.exists():
                continue
            shutil.copy2(path, target)
            copied += 1
    return copied


def main() -> None:
    ensure_empty_dir(OUT)
    copied_base = copy_tree(BASE, OUT)
    copied_targeted = copy_tree(TARGETED, OUT)

    print(f"Copied base files: {copied_base}")
    print(f"Copied targeted files: {copied_targeted}")
    print("\n=== Final counts ===")
    for subdir in SUBDIRS:
        count = len(list((OUT / 'train' / subdir).glob('*')))
        print(f"  {subdir:12}: {count}")


if __name__ == "__main__":
    main()
