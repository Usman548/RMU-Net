#!/usr/bin/env python3
"""Train RMU-Net for BraTS brain tumor segmentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rmu_net.config import TrainConfig
from rmu_net.train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RMU-Net (Saeed et al., Electronics 2021) on BraTS MRI data.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/BraTS2020/Training"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--synthetic-samples", type=int, default=0, help="Use synthetic slices when BraTS data is missing")
    parser.add_argument("--demo", action="store_true", help="Quick demo run (2 epochs, synthetic data)")
    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        use_augmentation=not args.no_augmentation,
        synthetic_samples=args.synthetic_samples,
        demo_epochs=2 if args.demo else 0,
    )
    if args.demo and config.synthetic_samples == 0:
        config.synthetic_samples = 64

    train(config)


if __name__ == "__main__":
    main()
