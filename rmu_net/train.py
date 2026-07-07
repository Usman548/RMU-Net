from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from rmu_net.config import TrainConfig
from rmu_net.data.dataset import BraTSSliceDataset, discover_brats_cases
from rmu_net.metrics import region_metrics, summarize_region_metrics
from rmu_net.models.rmu_net import RMUNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dataloaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    cases = discover_brats_cases(config.data_dir)
    if cases:
        split_idx = int(len(cases) * config.train_split)
        train_cases = cases[:split_idx] or cases
        val_cases = cases[split_idx:] or cases[-max(1, len(cases) // 5):]
        train_ds = BraTSSliceDataset(
            config.data_dir,
            image_size=config.image_size,
            augment=config.use_augmentation,
            case_dirs=train_cases,
        )
        val_ds = BraTSSliceDataset(
            config.data_dir,
            image_size=config.image_size,
            augment=False,
            case_dirs=val_cases,
        )
    else:
        total = max(config.synthetic_samples, 64)
        train_count = int(total * config.train_split)
        full = BraTSSliceDataset(
            config.data_dir,
            image_size=config.image_size,
            augment=config.use_augmentation,
            synthetic_samples=total,
        )
        train_ds, val_ds = random_split(
            full,
            [train_count, total - train_count],
            generator=torch.Generator().manual_seed(config.seed),
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader


def train_one_epoch(
    model: RMUNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        main_logits, deep_logits = model.forward_with_deep_supervision(images)
        loss = criterion(main_logits, masks) + 0.4 * criterion(deep_logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(model: RMUNet, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    all_metrics: list[dict] = []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        total_loss += criterion(logits, masks).item()
        preds = logits.argmax(dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for pred, target in zip(preds, targets):
            all_metrics.append(region_metrics(pred, target))
    summary = summarize_region_metrics(all_metrics) if all_metrics else {}
    return total_loss / max(len(loader), 1), summary


def train(config: TrainConfig) -> Path:
    set_seed(config.seed)
    config.ensure_dirs()
    device = get_device(config.device)

    train_loader, val_loader = build_dataloaders(config)
    model = RMUNet(in_channels=config.in_channels, num_classes=config.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_reduce_factor,
        patience=config.lr_reduce_patience,
    )

    best_path = config.checkpoint_dir / "rmu_net_best.pt"
    best_loss = float("inf")
    patience_counter = 0
    max_epochs = config.demo_epochs if config.demo_epochs > 0 else config.epochs
    history: list[dict] = []

    print(f"Training RMU-Net on {device} for up to {max_epochs} epochs")
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, metrics = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        dice_wt = metrics.get("WT", {}).get("dice", 0.0)
        dice_tc = metrics.get("TC", {}).get("dice", 0.0)
        dice_et = metrics.get("ET", {}).get("dice", 0.0)
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"| Dice WT={dice_wt:.3f} TC={dice_tc:.3f} ET={dice_et:.3f}"
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "metrics": metrics,
        }
        history.append(record)

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "metrics": metrics,
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    history_path = config.output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint saved to {best_path}")
    return best_path
