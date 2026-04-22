#!/usr/bin/env python3
"""Train MacBook transfer learning encoder using the paired real/fake datasets."""

import argparse
import logging
import sys
from pathlib import Path


GLACE_ROOT = Path("/home/user/glace-3d")
if str(GLACE_ROOT) not in sys.path:
    sys.path.insert(0, str(GLACE_ROOT))

from encoder_trainer import TrainerEncoder  # noqa: E402


class Options:
    def __init__(self, experiment_name: str, max_iterations: int):
        self.use_half = False
        self.image_height = 480
        self.aug_rotation = 40
        self.aug_scale_min = 240 / 480
        self.aug_scale_max = 960 / 480

        self.encoder_path = str(GLACE_ROOT / "ace_encoder_pretrained.pt")
        self.data_path = "/home/user/Documents/data/GLACE"

        self.dataset_names = [
            "macbook_A_transfer_train_clean",
            "macbook_A_transfer_val_clean",
        ]
        self.val_dataset_name = "macbook_A_transfer_val_clean"

        # Keep the real-scene head fixed and adapt the encoder to work with it.
        self.head_paths = {
            "macbook_A_transfer_train_clean": str(GLACE_ROOT / "output" / "macbook_A_real_v1.pt"),
            "macbook_A_transfer_val_clean": str(GLACE_ROOT / "output" / "macbook_A_real_v1.pt"),
        }

        self.batch_size = 1
        self.num_epochs = 15
        self.max_iterations = max_iterations
        self.gradient_accumulation_samples = 16
        self.validation_frequency = 50

        self.iter_val_limit = 32
        self.epoch_val_limit = 100

        self.learning_rate = 1e-5
        self.clip_norm = 0.1

        self.loss_function = "combined"
        self.use_coords = "loss"
        self.median = False
        self.coords_scale = 0.002

        self.use_cosine = "track"
        self.cosine_weights = (0.5, 0.3, 0.2)
        self.use_magnitude = "track"

        self.experiment_name = experiment_name
        self.output_path = str(GLACE_ROOT / "output_encoder" / f"{experiment_name}.pt")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", default="macbook_transfer_v1")
    parser.add_argument("--max-iterations", type=int, default=12000)
    parser.add_argument(
        "--extra-train-dataset",
        action="append",
        default=[],
        help="Optional extra GLACE transfer dataset names under /home/user/Documents/data/GLACE",
    )
    args = parser.parse_args()

    options = Options(
        experiment_name=args.experiment_name,
        max_iterations=args.max_iterations,
    )

    for dataset_name in args.extra_train_dataset:
        if dataset_name in options.dataset_names:
            continue
        options.dataset_names.insert(-1, dataset_name)
        options.head_paths[dataset_name] = str(GLACE_ROOT / "output" / "macbook_A_real_v1.pt")

    print(f"Training {options.experiment_name}")
    trainer = TrainerEncoder(options)
    val_loss = trainer.train()
    print(f"Finished. Best validation loss: {val_loss:.6f}")


if __name__ == "__main__":
    main()
