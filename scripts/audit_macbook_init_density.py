"""Audit valid sparse scene-coordinate pixels in all MacBook GLACE init files."""

from pathlib import Path

import numpy as np
import torch


SCENE = Path("/home/user/Documents/data/GLACE/macbook_A_real")


def main() -> None:
    for split in ["train", "test"]:
        rows = []
        coord_values = []
        for path in sorted((SCENE / split / "init").glob("*.dat")):
            coords = torch.load(path, map_location="cpu")
            valid = coords.abs().sum(dim=0) != 0
            rows.append((int(valid.sum()), path.stem, tuple(coords.shape)))
            if valid.any():
                coord_values.append(coords[:, valid].T.numpy())

        rows_sorted = sorted(rows)
        counts = [row[0] for row in rows_sorted]
        arr = np.vstack(coord_values)

        print(f"\n=== {split} ===")
        print("files:", len(rows_sorted))
        print("valid pixels min/median/max:", min(counts), int(np.median(counts)), max(counts))
        print("lowest 8:")
        for row in rows_sorted[:8]:
            print(" ", row)
        print("coord percentile 1:", np.round(np.percentile(arr, 1, axis=0), 2).tolist())
        print("coord percentile 99:", np.round(np.percentile(arr, 99, axis=0), 2).tolist())


if __name__ == "__main__":
    main()
