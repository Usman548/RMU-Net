from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    data_dir: Path = Path("data/BraTS2020/Training")
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")
    image_size: int = 224
    in_channels: int = 4
    num_classes: int = 4
    batch_size: int = 16
    epochs: int = 200
    learning_rate: float = 1e-4
    train_split: float = 0.8
    num_workers: int = 0
    device: str = "cuda"
    early_stop_patience: int = 10
    lr_reduce_patience: int = 5
    lr_reduce_factor: float = 0.4
    seed: int = 42
    use_augmentation: bool = True
    synthetic_samples: int = 0
    demo_epochs: int = 0

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
