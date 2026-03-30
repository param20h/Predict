"""
PREDICT - End-to-End Inference Pipeline
CT Scan → Preprocessing → Segmentation → Agatston Score → Clinical Report
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.config import get_config, get_device
from src.data.dicom_loader import load_scan
from src.data.preprocessing import preprocess_scan, normalize_hu
from src.models.model_factory import get_model
from src.clinical.agatston import compute_agatston_score_volume
from src.clinical.risk_stratification import classify_risk, generate_clinical_report


def run_pipeline(
    scan_path: str,
    model_path: str,
    config: Optional[Dict] = None,
    device: Optional[torch.device] = None,
    save_outputs: bool = True,
    output_dir: Optional[str] = None,
) -> Dict:
    """Run the full CAC scoring pipeline on a single CT scan.

    Pipeline:
        1. Load CT scan (DICOM or NIfTI)
        2. Preprocess (resample, window, normalize)
        3. Run segmentation model (slice by slice)
        4. Compute Agatston score from predicted mask + original HU
        5. Generate clinical report

    Args:
        scan_path: Path to DICOM directory or NIfTI file.
        model_path: Path to trained model checkpoint (.pth).
        config: Configuration dict (loads default if None).
        device: Compute device.
        save_outputs: Whether to save predicted masks and report.
        output_dir: Output directory.

    Returns:
        Dict with score, risk category, mask, and metadata.
    """
    if config is None:
        config = get_config()
    if device is None:
        device = get_device()

    print(f"\n{'='*60}")
    print(f"[PREDICT] Running CAC Scoring Pipeline")
    print(f"{'='*60}")
    print(f"  Scan: {scan_path}")
    print(f"  Model: {model_path}")

    # ========================================
    # Step 1: Load CT scan
    # ========================================
    print("\n[Step 1/5] Loading CT scan...")
    raw_volume, metadata = load_scan(scan_path)
    print(f"  Shape: {raw_volume.shape}")
    print(f"  Spacing: {metadata['pixel_spacing']} mm")
    print(f"  Slices: {metadata['num_slices']}")

    # Keep original HU volume for Agatston calculation
    hu_volume = raw_volume.copy()

    # ========================================
    # Step 2: Preprocess
    # ========================================
    print("\n[Step 2/5] Preprocessing...")
    processed_volume, _, proc_metadata = preprocess_scan(
        raw_volume, metadata, config
    )
    print(f"  Processed shape: {processed_volume.shape}")

    # ========================================
    # Step 3: Segmentation
    # ========================================
    print("\n[Step 3/5] Running segmentation model...")
    model = get_model(config)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    threshold = config["evaluation"].get("threshold", 0.5)
    predicted_mask = np.zeros_like(processed_volume)

    with torch.no_grad():
        for i in range(processed_volume.shape[0]):
            # Prepare slice: (1, 1, H, W)
            slice_tensor = torch.from_numpy(
                processed_volume[i]
            ).unsqueeze(0).unsqueeze(0).float().to(device)

            # Forward pass
            output = model(slice_tensor)
            prob = torch.sigmoid(output)
            pred = (prob > threshold).float()

            predicted_mask[i] = pred.squeeze().cpu().numpy()

    calcium_slices = (predicted_mask.sum(axis=(1, 2)) > 0).sum()
    print(f"  Calcium detected in {calcium_slices}/{processed_volume.shape[0]} slices")

    # ========================================
    # Step 4: Agatston Score
    # ========================================
    print("\n[Step 4/5] Computing Agatston score...")

    # Use original HU values with predicted mask for scoring
    # Resize mask back to original volume dimensions if needed
    if hu_volume.shape != predicted_mask.shape:
        from src.data.preprocessing import resample_mask
        scoring_mask = resample_mask(
            predicted_mask,
            original_spacing=tuple(config["data"]["voxel_spacing"]),
            target_spacing=(
                metadata["pixel_spacing"][0],
                metadata["pixel_spacing"][1],
                metadata["slice_thickness"],
            ),
        )
        # Crop/pad to match original
        if scoring_mask.shape != hu_volume.shape:
            min_d = min(scoring_mask.shape[0], hu_volume.shape[0])
            min_h = min(scoring_mask.shape[1], hu_volume.shape[1])
            min_w = min(scoring_mask.shape[2], hu_volume.shape[2])
            scoring_mask_final = np.zeros_like(hu_volume)
            scoring_mask_final[:min_d, :min_h, :min_w] = scoring_mask[:min_d, :min_h, :min_w]
            scoring_mask = scoring_mask_final
    else:
        scoring_mask = predicted_mask

    agatston_result = compute_agatston_score_volume(
        hu_volume=hu_volume,
        calcium_mask_volume=scoring_mask,
        pixel_spacing=tuple(metadata["pixel_spacing"]),
        slice_thickness=metadata["slice_thickness"],
        min_lesion_area_mm2=config["agatston"]["min_lesion_area_mm2"],
        hu_threshold=config["data"]["calcium_threshold_hu"],
    )

    print(f"  Agatston Score: {agatston_result['total_score']:.1f}")
    print(f"  Total Lesions: {agatston_result['total_lesions']}")
    print(f"  Calcium Volume: {agatston_result['calcium_volume_mm3']:.1f} mm³")

    # ========================================
    # Step 5: Risk Classification & Report
    # ========================================
    print("\n[Step 5/5] Generating clinical report...")

    risk = classify_risk(agatston_result["total_score"])
    report = generate_clinical_report(
        agatston_score=agatston_result["total_score"],
        calcium_volume_mm3=agatston_result["calcium_volume_mm3"],
        num_lesions=agatston_result["total_lesions"],
    )

    print(f"\n{report}")

    # ========================================
    # Save outputs
    # ========================================
    if save_outputs and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save predicted mask
        np.save(output_dir / "predicted_mask.npy", predicted_mask)

        # Save report
        with open(output_dir / "clinical_report.txt", "w") as f:
            f.write(report)

        # Save scores
        import json
        scores = {
            "agatston_score": agatston_result["total_score"],
            "calcium_volume_mm3": agatston_result["calcium_volume_mm3"],
            "total_lesions": agatston_result["total_lesions"],
            "risk_category": risk["category"],
            "risk_label": risk["label"],
        }
        with open(output_dir / "scores.json", "w") as f:
            json.dump(scores, f, indent=2)

        print(f"\n[PREDICT] Outputs saved to: {output_dir}")

    return {
        "agatston_score": agatston_result["total_score"],
        "agatston_details": agatston_result,
        "risk": risk,
        "report": report,
        "predicted_mask": predicted_mask,
        "metadata": metadata,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PREDICT - CAC Scoring Pipeline")
    parser.add_argument("--scan", required=True, help="Path to CT scan (DICOM dir or NIfTI file)")
    parser.add_argument("--model", required=True, help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--output", default="outputs/predictions", help="Output directory")
    parser.add_argument("--config", default=None, help="Path to config.yaml")

    args = parser.parse_args()

    config = get_config() if args.config is None else None

    result = run_pipeline(
        scan_path=args.scan,
        model_path=args.model,
        config=config,
        output_dir=args.output,
    )
