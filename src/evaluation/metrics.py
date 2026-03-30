"""
PREDICT - Evaluation Metrics
All segmentation metrics for calcium detection evaluation.
"""

import numpy as np
import torch
from typing import Dict


def dice_coefficient(
    preds: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Compute Dice coefficient.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Args:
        preds: Binary predictions (B, 1, H, W).
        targets: Ground truth masks (B, 1, H, W).
        smooth: Smoothing to avoid division by zero.

    Returns:
        Mean Dice score across batch.
    """
    preds_flat = preds.reshape(preds.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Compute Intersection over Union (Jaccard Index).

    IoU = |A ∩ B| / |A ∪ B|
    """
    preds_flat = preds.reshape(preds.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()


def precision_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Compute precision = TP / (TP + FP)."""
    preds_flat = preds.reshape(preds.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)

    tp = (preds_flat * targets_flat).sum(dim=1)
    fp = (preds_flat * (1 - targets_flat)).sum(dim=1)

    precision = (tp + smooth) / (tp + fp + smooth)
    return precision.mean().item()


def recall_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Compute recall = TP / (TP + FN)."""
    preds_flat = preds.reshape(preds.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)

    tp = (preds_flat * targets_flat).sum(dim=1)
    fn = ((1 - preds_flat) * targets_flat).sum(dim=1)

    recall = (tp + smooth) / (tp + fn + smooth)
    return recall.mean().item()


def hausdorff_distance(
    preds: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Compute 95th percentile Hausdorff distance.

    Measures the maximum surface distance between prediction and ground truth.

    Args:
        preds: Binary prediction mask (H, W) or (B, H, W).
        targets: Ground truth mask.

    Returns:
        95th percentile Hausdorff distance in pixels.
    """
    from scipy.ndimage import distance_transform_edt

    if preds.ndim == 2:
        preds = preds[np.newaxis, ...]
        targets = targets[np.newaxis, ...]

    distances = []
    for pred, target in zip(preds, targets):
        if pred.sum() == 0 and target.sum() == 0:
            distances.append(0.0)
            continue
        if pred.sum() == 0 or target.sum() == 0:
            distances.append(float("inf"))
            continue

        # Distance from prediction boundary to target boundary
        dist_pred = distance_transform_edt(1 - pred)
        dist_target = distance_transform_edt(1 - target)

        # Surface distances
        surface_pred = pred.astype(bool)
        surface_target = target.astype(bool)

        d_pred_to_target = dist_target[surface_pred]
        d_target_to_pred = dist_pred[surface_target]

        all_distances = np.concatenate([d_pred_to_target, d_target_to_pred])
        hd95 = np.percentile(all_distances, 95) if len(all_distances) > 0 else 0.0
        distances.append(hd95)

    return float(np.mean(distances))


def volume_similarity(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Compute volume similarity.

    VS = 1 - |V_pred - V_target| / (V_pred + V_target)
    """
    v_pred = preds.sum().item()
    v_target = targets.sum().item()

    if v_pred + v_target == 0:
        return 1.0

    return 1.0 - abs(v_pred - v_target) / (v_pred + v_target)


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    """Compute all segmentation metrics.

    Args:
        preds: Binary predictions (B, 1, H, W).
        targets: Ground truth masks (B, 1, H, W).

    Returns:
        Dict of metric name → value.
    """
    metrics = {
        "dice": dice_coefficient(preds, targets),
        "iou": iou_score(preds, targets),
        "precision": precision_score(preds, targets),
        "recall": recall_score(preds, targets),
        "volume_similarity": volume_similarity(preds, targets),
    }

    # Hausdorff is expensive — compute on numpy
    try:
        preds_np = preds.squeeze(1).cpu().numpy()
        targets_np = targets.squeeze(1).cpu().numpy()
        metrics["hausdorff_95"] = hausdorff_distance(preds_np, targets_np)
    except Exception:
        metrics["hausdorff_95"] = float("nan")

    return metrics
