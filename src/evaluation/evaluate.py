"""
PREDICT - Model Evaluation Pipeline
Load trained model, run on test set, compute all metrics, export results.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    save_predictions: bool = True,
    output_dir: Optional[str] = None,
) -> Dict:
    """Run evaluation on test set and compute all metrics.

    Args:
        model: Trained model.
        test_loader: Test DataLoader.
        device: Compute device.
        threshold: Binarization threshold.
        save_predictions: Whether to save predicted masks.
        output_dir: Directory to save predictions and results.

    Returns:
        Dict with per-sample and aggregate metrics.
    """
    model.eval()
    model = model.to(device)

    all_results = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            patient_ids = batch["patient_id"]
            slice_indices = batch["slice_idx"]

            # Forward pass
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = (probs > threshold).float()

            # Per-sample metrics
            for i in range(images.shape[0]):
                pred_i = preds[i : i + 1]
                mask_i = masks[i : i + 1]

                metrics = compute_metrics(pred_i, mask_i)
                metrics["patient_id"] = patient_ids[i]
                metrics["slice_idx"] = int(slice_indices[i])
                metrics["has_calcium_gt"] = bool(mask_i.sum() > 0)
                metrics["has_calcium_pred"] = bool(pred_i.sum() > 0)

                all_results.append(metrics)

            all_preds.append(preds.cpu())
            all_targets.append(masks.cpu())

    # Aggregate metrics
    df = pd.DataFrame(all_results)

    aggregate = {
        "dice_mean": df["dice"].mean(),
        "dice_std": df["dice"].std(),
        "iou_mean": df["iou"].mean(),
        "precision_mean": df["precision"].mean(),
        "recall_mean": df["recall"].mean(),
        "hausdorff_95_mean": df["hausdorff_95"].mean(),
        "num_samples": len(df),
        "num_with_calcium": df["has_calcium_gt"].sum(),
    }

    # Metrics on calcium-positive slices only
    calcium_df = df[df["has_calcium_gt"]]
    if len(calcium_df) > 0:
        aggregate["dice_calcium_only"] = calcium_df["dice"].mean()
        aggregate["recall_calcium_only"] = calcium_df["recall"].mean()
        aggregate["precision_calcium_only"] = calcium_df["precision"].mean()

    # Print summary
    print(f"\n{'='*60}")
    print(f"[PREDICT] Evaluation Results")
    print(f"{'='*60}")
    print(f"  Samples:    {aggregate['num_samples']}")
    print(f"  With Ca²⁺:  {aggregate['num_with_calcium']}")
    print(f"  Dice:       {aggregate['dice_mean']:.4f} ± {aggregate['dice_std']:.4f}")
    print(f"  IoU:        {aggregate['iou_mean']:.4f}")
    print(f"  Precision:  {aggregate['precision_mean']:.4f}")
    print(f"  Recall:     {aggregate['recall_mean']:.4f}")
    print(f"  HD95:       {aggregate['hausdorff_95_mean']:.2f} px")

    if "dice_calcium_only" in aggregate:
        print(f"\n  --- Calcium-Positive Slices Only ---")
        print(f"  Dice:       {aggregate['dice_calcium_only']:.4f}")
        print(f"  Precision:  {aggregate['precision_calcium_only']:.4f}")
        print(f"  Recall:     {aggregate['recall_calcium_only']:.4f}")

    print(f"{'='*60}")

    # Save results
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_dir / "per_sample_results.csv", index=False)
        pd.Series(aggregate).to_csv(output_dir / "aggregate_results.csv")
        print(f"\n[PREDICT] Results saved to: {output_dir}")

    return {
        "per_sample": df,
        "aggregate": aggregate,
        "predictions": torch.cat(all_preds, dim=0) if save_predictions else None,
        "targets": torch.cat(all_targets, dim=0) if save_predictions else None,
    }


if __name__ == "__main__":
    """CLI: Evaluate a trained model on the test set."""
    import sys
    from src.config import get_config, get_device
    from src.models.model_factory import get_model
    from src.data.dataset import get_dataloaders
    from src.training.trainer import Trainer

    config = get_config()
    device = get_device()

    # Load model
    model = get_model(config)
    checkpoint_path = Path(config["paths"]["checkpoints"]) / "best_model.pth"

    if not checkpoint_path.exists():
        print(f"[ERROR] No checkpoint found at: {checkpoint_path}")
        sys.exit(1)

    Trainer.load_checkpoint(str(checkpoint_path), model, device=device)

    # Load test data
    loaders = get_dataloaders(config)

    # Evaluate
    results = evaluate_model(
        model=model,
        test_loader=loaders["test"],
        device=device,
        threshold=config["evaluation"]["threshold"],
        output_dir=config["paths"]["predictions"],
    )
