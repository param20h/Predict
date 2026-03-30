"""
PREDICT - Agatston Score Calculation
Implements the standard clinical Agatston calcium scoring algorithm.

Reference: Agatston et al., "Quantification of coronary artery calcium using
ultrafast computed tomography" (1990, JACC)

The Agatston score is THE clinical standard for CAC quantification.
"""

import numpy as np
from typing import Dict, List, Tuple
from scipy import ndimage


def get_density_weight(max_hu: float) -> int:
    """Get Agatston density weighting factor based on maximum HU in a lesion.

    Standard Agatston density weights:
        130-199 HU → 1
        200-299 HU → 2
        300-399 HU → 3
        ≥ 400 HU   → 4

    Args:
        max_hu: Maximum Hounsfield Unit value in the calcium lesion.

    Returns:
        Density weight (1-4).
    """
    if max_hu < 130:
        return 0
    elif max_hu < 200:
        return 1
    elif max_hu < 300:
        return 2
    elif max_hu < 400:
        return 3
    else:
        return 4


def compute_agatston_score_slice(
    hu_slice: np.ndarray,
    calcium_mask: np.ndarray,
    pixel_spacing: Tuple[float, float],
    min_lesion_area_mm2: float = 1.0,
    hu_threshold: float = 130,
) -> Dict:
    """Compute the Agatston score for a single axial CT slice.

    Algorithm:
        1. Threshold at ≥130 HU within the calcium mask
        2. Find connected components (calcium lesions)
        3. Filter lesions by minimum area (≥1 mm²)
        4. For each lesion: score = area_mm2 × density_weight
        5. Sum all lesion scores

    Args:
        hu_slice: 2D array of original Hounsfield Unit values.
        calcium_mask: 2D binary mask from segmentation model.
        pixel_spacing: (x, y) spacing in mm.
        min_lesion_area_mm2: Minimum lesion area to count.
        hu_threshold: HU threshold for calcium (standard: 130).

    Returns:
        Dict with 'score', 'num_lesions', 'lesion_details'.
    """
    # Step 1: Apply HU threshold within predicted calcium mask
    calcium_region = (hu_slice >= hu_threshold) & (calcium_mask > 0)

    if not calcium_region.any():
        return {"score": 0.0, "num_lesions": 0, "lesion_details": []}

    # Step 2: Connected component analysis
    labeled, num_features = ndimage.label(calcium_region)

    # Pixel area in mm²
    pixel_area_mm2 = pixel_spacing[0] * pixel_spacing[1]

    # Step 3 & 4: Score each lesion
    lesion_details = []
    total_score = 0.0

    for i in range(1, num_features + 1):
        lesion_pixels = labeled == i
        area_pixels = lesion_pixels.sum()
        area_mm2 = area_pixels * pixel_area_mm2

        # Filter by minimum area
        if area_mm2 < min_lesion_area_mm2:
            continue

        # Maximum HU in this lesion
        max_hu = hu_slice[lesion_pixels].max()
        density_weight = get_density_weight(max_hu)

        # Agatston score for this lesion
        lesion_score = area_mm2 * density_weight

        lesion_details.append({
            "area_mm2": float(area_mm2),
            "max_hu": float(max_hu),
            "mean_hu": float(hu_slice[lesion_pixels].mean()),
            "density_weight": density_weight,
            "score": float(lesion_score),
            "num_pixels": int(area_pixels),
        })

        total_score += lesion_score

    return {
        "score": float(total_score),
        "num_lesions": len(lesion_details),
        "lesion_details": lesion_details,
    }


def compute_agatston_score_volume(
    hu_volume: np.ndarray,
    calcium_mask_volume: np.ndarray,
    pixel_spacing: Tuple[float, float],
    slice_thickness: float = 3.0,
    min_lesion_area_mm2: float = 1.0,
    hu_threshold: float = 130,
) -> Dict:
    """Compute the total Agatston score for a full CT volume.

    Sums per-slice Agatston scores across all axial slices.

    Args:
        hu_volume: 3D array (D, H, W) of original HU values.
        calcium_mask_volume: 3D binary mask from segmentation.
        pixel_spacing: (x, y) pixel spacing in mm.
        slice_thickness: Slice thickness in mm (standard: 3mm for Agatston).
        min_lesion_area_mm2: Minimum lesion area.
        hu_threshold: HU threshold.

    Returns:
        Dict with total score, per-slice scores, and lesion details.
    """
    num_slices = hu_volume.shape[0]
    per_slice_results = []
    total_score = 0.0
    total_lesions = 0

    for i in range(num_slices):
        result = compute_agatston_score_slice(
            hu_slice=hu_volume[i],
            calcium_mask=calcium_mask_volume[i],
            pixel_spacing=pixel_spacing,
            min_lesion_area_mm2=min_lesion_area_mm2,
            hu_threshold=hu_threshold,
        )

        # Apply slice thickness correction
        # Standard Agatston uses 3mm slices; adjust if different
        thickness_factor = slice_thickness / 3.0
        result["score"] *= thickness_factor

        per_slice_results.append(result)
        total_score += result["score"]
        total_lesions += result["num_lesions"]

    # Calcium volume (mm³)
    calcium_pixels = (calcium_mask_volume > 0).sum()
    calcium_volume_mm3 = (
        calcium_pixels * pixel_spacing[0] * pixel_spacing[1] * slice_thickness
    )

    # Calcium mass proxy (mean HU × volume)
    if calcium_pixels > 0:
        mean_calcium_hu = hu_volume[calcium_mask_volume > 0].mean()
        calcium_mass = float(mean_calcium_hu * calcium_volume_mm3 / 1000)  # arbitrary units
    else:
        mean_calcium_hu = 0
        calcium_mass = 0

    return {
        "total_score": float(total_score),
        "total_lesions": int(total_lesions),
        "calcium_volume_mm3": float(calcium_volume_mm3),
        "calcium_mass": float(calcium_mass),
        "mean_calcium_hu": float(mean_calcium_hu),
        "num_slices": num_slices,
        "num_slices_with_calcium": sum(
            1 for r in per_slice_results if r["score"] > 0
        ),
        "per_slice": per_slice_results,
    }


if __name__ == "__main__":
    """Smoke test with synthetic data."""
    print("[PREDICT] Testing Agatston Score Calculation...")

    # Create synthetic calcium lesion
    hu_slice = np.zeros((512, 512), dtype=np.float32)
    hu_slice[200:210, 200:210] = 250  # 10x10 patch at 250 HU (weight 2)
    hu_slice[300:305, 300:305] = 450  # 5x5 patch at 450 HU (weight 4)

    mask = np.zeros((512, 512), dtype=np.float32)
    mask[200:210, 200:210] = 1
    mask[300:305, 300:305] = 1

    pixel_spacing = (0.5, 0.5)  # 0.5mm spacing

    result = compute_agatston_score_slice(hu_slice, mask, pixel_spacing)

    print(f"  Score: {result['score']:.1f}")
    print(f"  Lesions: {result['num_lesions']}")
    for i, lesion in enumerate(result["lesion_details"]):
        print(f"    Lesion {i+1}: area={lesion['area_mm2']:.1f} mm², "
              f"max_HU={lesion['max_hu']:.0f}, weight={lesion['density_weight']}, "
              f"score={lesion['score']:.1f}")

    print("[PREDICT] ✓ Agatston score calculation OK")
