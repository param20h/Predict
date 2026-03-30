"""
PREDICT - Loss Functions for Segmentation
Handles extreme class imbalance (calcium regions are tiny compared to background).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss — primary metric for segmentation with class imbalance.

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice

    Smooth factor prevents division by zero.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Flatten
        probs_flat = probs.reshape(-1)
        targets_flat = targets.reshape(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy + Dice Loss.

    BCE provides stable gradients everywhere.
    Dice handles class imbalance.
    Combined = best of both worlds.

    Args:
        bce_weight: Weight for BCE component (0-1).
        dice_weight: Weight for Dice component (0-1).
    """

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """Focal Loss for extreme class imbalance.

    Down-weights easy examples, focuses on hard positives (calcium pixels).

    FL = -α * (1 - p)^γ * log(p)

    Args:
        alpha: Weighting factor for positive class.
        gamma: Focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        # p_t = p for positive, (1-p) for negative
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_weight = alpha_t * (1 - p_t).pow(self.gamma)
        loss = focal_weight * bce

        return loss.mean()


class TverskyLoss(nn.Module):
    """Tversky Loss — configurable precision/recall tradeoff.

    Generalizes Dice loss with separate weights for false positives and false negatives.

    If alpha = beta = 0.5 → equivalent to Dice Loss.
    Higher beta → penalizes false negatives more (better recall).

    Args:
        alpha: Weight for false positives.
        beta: Weight for false negatives.
        smooth: Smoothing factor.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        probs_flat = probs.reshape(-1)
        targets_flat = targets.reshape(-1)

        tp = (probs_flat * targets_flat).sum()
        fp = ((1 - targets_flat) * probs_flat).sum()
        fn = (targets_flat * (1 - probs_flat)).sum()

        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )

        return 1.0 - tversky


def get_loss_function(name: str, **kwargs) -> nn.Module:
    """Factory function for loss functions.

    Args:
        name: One of 'dice', 'bce_dice', 'focal', 'tversky'.

    Returns:
        Loss module.
    """
    losses = {
        "dice": DiceLoss,
        "bce_dice": BCEDiceLoss,
        "focal": FocalLoss,
        "tversky": TverskyLoss,
    }

    if name not in losses:
        raise ValueError(f"Unknown loss: {name}. Choose from {list(losses.keys())}")

    return losses[name](**kwargs)
