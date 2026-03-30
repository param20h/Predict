"""
PREDICT - Visualization Utilities
Segmentation overlays, training curves, and metric distributions.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


# Set style
sns.set_theme(style="darkgrid", context="paper", font_scale=1.2)
plt.rcParams["figure.dpi"] = 150


def plot_segmentation_overlay(
    image: np.ndarray,
    ground_truth: np.ndarray = None,
    prediction: np.ndarray = None,
    title: str = "",
    save_path: Optional[str] = None,
    alpha: float = 0.4,
):
    """Plot CT slice with segmentation overlays.

    Args:
        image: 2D array (H, W) — normalized CT slice.
        ground_truth: 2D binary mask — ground truth.
        prediction: 2D binary mask — model prediction.
        title: Plot title.
        save_path: Path to save figure.
        alpha: Overlay transparency.
    """
    num_plots = 1 + (ground_truth is not None) + (prediction is not None)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 6))

    if num_plots == 1:
        axes = [axes]

    # Original image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("CT Slice")
    axes[0].axis("off")

    idx = 1

    # Ground truth overlay
    if ground_truth is not None:
        axes[idx].imshow(image, cmap="gray")
        mask_overlay = np.ma.masked_where(ground_truth == 0, ground_truth)
        axes[idx].imshow(mask_overlay, cmap="Reds", alpha=alpha, vmin=0, vmax=1)
        axes[idx].set_title("Ground Truth")
        axes[idx].axis("off")
        idx += 1

    # Prediction overlay
    if prediction is not None:
        axes[idx].imshow(image, cmap="gray")
        pred_overlay = np.ma.masked_where(prediction == 0, prediction)
        axes[idx].imshow(pred_overlay, cmap="Blues", alpha=alpha, vmin=0, vmax=1)
        axes[idx].set_title("Prediction")
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_comparison(
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    metrics: Dict[str, float] = None,
    title: str = "",
    save_path: Optional[str] = None,
):
    """Plot GT vs Prediction comparison with TP/FP/FN overlay.

    Green = True Positive, Red = False Positive, Yellow = False Negative.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original with GT
    axes[0].imshow(image, cmap="gray")
    gt_overlay = np.ma.masked_where(ground_truth == 0, ground_truth)
    axes[0].imshow(gt_overlay, cmap="Reds", alpha=0.5)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    # Original with Prediction
    axes[1].imshow(image, cmap="gray")
    pred_overlay = np.ma.masked_where(prediction == 0, prediction)
    axes[1].imshow(pred_overlay, cmap="Blues", alpha=0.5)
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    # Error map: TP (green), FP (red), FN (yellow)
    gt_bool = ground_truth.astype(bool)
    pred_bool = prediction.astype(bool)

    error_map = np.zeros((*image.shape[:2], 3), dtype=np.float32)
    tp = gt_bool & pred_bool
    fp = ~gt_bool & pred_bool
    fn = gt_bool & ~pred_bool

    error_map[tp] = [0, 1, 0]  # Green
    error_map[fp] = [1, 0, 0]  # Red
    error_map[fn] = [1, 1, 0]  # Yellow

    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(error_map, alpha=0.6)

    # Legend
    patches = [
        mpatches.Patch(color="green", label="True Positive"),
        mpatches.Patch(color="red", label="False Positive"),
        mpatches.Patch(color="yellow", label="False Negative"),
    ]
    axes[2].legend(handles=patches, loc="upper right", fontsize=8)
    axes[2].set_title("Error Map")
    axes[2].axis("off")

    # Add metrics text
    if metrics:
        metrics_str = " | ".join([f"{k}: {v:.3f}" for k, v in metrics.items()])
        fig.suptitle(f"{title}\n{metrics_str}", fontsize=12, fontweight="bold")
    else:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
):
    """Plot training loss, validation loss, and validation Dice over epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    # Val Dice
    axes[1].plot(epochs, history["val_dice"], "g-", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_title("Validation Dice")

    # Learning rate
    axes[2].plot(epochs, history["lr"], "purple", linewidth=2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("Learning Rate Schedule")
    axes[2].set_yscale("log")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_dice_distribution(
    dice_scores: List[float],
    title: str = "Dice Score Distribution",
    save_path: Optional[str] = None,
):
    """Plot histogram of Dice scores across test samples."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(dice_scores, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(np.mean(dice_scores), color="red", linestyle="--",
               label=f"Mean: {np.mean(dice_scores):.3f}", linewidth=2)
    ax.axvline(np.median(dice_scores), color="orange", linestyle="--",
               label=f"Median: {np.median(dice_scores):.3f}", linewidth=2)

    ax.set_xlabel("Dice Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_hu_distribution(
    volume: np.ndarray,
    title: str = "Hounsfield Unit Distribution",
    save_path: Optional[str] = None,
):
    """Plot HU value distribution of a CT volume."""
    fig, ax = plt.subplots(figsize=(10, 5))

    flat = volume.flatten()
    # Subsample for speed if large
    if len(flat) > 1_000_000:
        flat = np.random.choice(flat, 1_000_000, replace=False)

    ax.hist(flat, bins=200, edgecolor="none", alpha=0.7, color="teal")
    ax.axvline(130, color="red", linestyle="--", label="Calcium threshold (130 HU)", linewidth=2)
    ax.set_xlabel("Hounsfield Units")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(-1024, 2000)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
