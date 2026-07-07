from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rmu_net.config import TrainConfig
from rmu_net.data.dataset import BraTSSliceDataset, create_synthetic_brats_slice
from rmu_net.metrics import region_metrics
from rmu_net.models.rmu_net import RMUNet
from rmu_net.train import train


class RMUNetTests(unittest.TestCase):
    def test_model_forward(self) -> None:
        model = RMUNet(in_channels=4, num_classes=4)
        x = torch.randn(2, 4, 224, 224)
        out = model(x)
        self.assertEqual(out.shape, (2, 4, 224, 224))

    def test_synthetic_dataset(self) -> None:
        ds = BraTSSliceDataset(Path("missing"), synthetic_samples=8)
        self.assertEqual(len(ds), 8)
        image, mask = ds[0]
        self.assertEqual(image.shape, (4, 224, 224))
        self.assertEqual(mask.shape, (224, 224))

    def test_metrics(self) -> None:
        pred, target = create_synthetic_brats_slice(seed=0)
        scores = region_metrics(pred.astype(np.int64), target)
        self.assertIn("WT", scores)
        self.assertGreaterEqual(scores["WT"]["dice"], 0.0)

    def test_demo_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = TrainConfig(
                data_dir=root / "data",
                output_dir=root / "outputs",
                checkpoint_dir=root / "checkpoints",
                device="cpu",
                batch_size=4,
                demo_epochs=1,
                synthetic_samples=16,
                use_augmentation=True,
            )
            ckpt = train(config)
            self.assertTrue(ckpt.exists())


if __name__ == "__main__":
    unittest.main()
