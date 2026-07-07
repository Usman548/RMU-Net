from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rmu_net.config import TrainConfig
from rmu_net.data.dataset import BraTSSliceDataset
from rmu_net.metrics import region_metrics, summarize_region_metrics
from rmu_net.models.rmu_net import RMUNet
from rmu_net.train import get_device


@torch.no_grad()
def evaluate_checkpoint(checkpoint: Path, config: TrainConfig) -> dict:
    device = get_device(config.device)
    dataset = BraTSSliceDataset(
        config.data_dir,
        image_size=config.image_size,
        augment=False,
        synthetic_samples=config.synthetic_samples or 32,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    model = RMUNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    all_metrics = []
    for images, masks in loader:
        images = images.to(device)
        preds = model(images).argmax(dim=1).cpu().numpy()
        targets = masks.numpy()
        for pred, target in zip(preds, targets):
            all_metrics.append(region_metrics(pred, target))

    summary = summarize_region_metrics(all_metrics)
    report = {
        "checkpoint": str(checkpoint),
        "num_samples": len(dataset),
        "metrics": summary,
    }
    output = config.output_dir / "evaluation_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RMU-Net checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/rmu_net_best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/BraTS2020/Training"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--synthetic-samples", type=int, default=32)
    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        device=args.device,
        synthetic_samples=args.synthetic_samples,
    )
    report = evaluate_checkpoint(args.checkpoint, config)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
