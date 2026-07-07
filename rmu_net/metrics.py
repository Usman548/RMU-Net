from __future__ import annotations

import numpy as np


def brats_regions_from_labels(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Convert model/BraTS labels to ET, WT, TC binary masks."""
    # Support both BraTS native labels (1,2,4) and remapped labels (1,2,3)
    if labels.max() <= 3:
        et = labels == 3
        wt = np.isin(labels, [1, 2, 3])
        tc = np.isin(labels, [1, 3])
    else:
        et = labels == 4
        wt = np.isin(labels, [1, 2, 4])
        tc = np.isin(labels, [1, 4])
    return {"ET": et, "WT": wt, "TC": tc}


def dice_coefficient(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    return float((2.0 * intersection + eps) / (pred.sum() + target.sum() + eps))


def jaccard_coefficient(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return float((intersection + eps) / (union + eps))


def sensitivity(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    target = target.astype(bool)
    pred = pred.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fn = np.logical_and(~pred, target).sum()
    return float((tp + eps) / (tp + fn + eps))


def specificity(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    target = target.astype(bool)
    pred = pred.astype(bool)
    tn = np.logical_and(~pred, ~target).sum()
    fp = np.logical_and(pred, ~target).sum()
    return float((tn + eps) / (tn + fp + eps))


def region_metrics(pred_labels: np.ndarray, true_labels: np.ndarray) -> dict[str, dict[str, float]]:
    pred_regions = brats_regions_from_labels(pred_labels)
    true_regions = brats_regions_from_labels(true_labels)
    results: dict[str, dict[str, float]] = {}
    for name in ("ET", "WT", "TC"):
        pred = pred_regions[name]
        true = true_regions[name]
        results[name] = {
            "dice": dice_coefficient(pred, true),
            "jaccard": jaccard_coefficient(pred, true),
            "sensitivity": sensitivity(pred, true),
            "specificity": specificity(pred, true),
        }
    return results


def summarize_region_metrics(all_metrics: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for region in ("ET", "WT", "TC"):
        summary[region] = {}
        for metric in ("dice", "jaccard", "sensitivity", "specificity"):
            summary[region][metric] = float(np.mean([m[region][metric] for m in all_metrics]))
    return summary
