"""
PREDICT - CT Scan Preprocessing Pipeline
Handles HU windowing, normalization, resampling, and ROI cropping.
"""

import numpy as np
from typing import Dict, Optional, Tuple


def apply_hu_windowing(
    volume: np.ndarray,
    window_center: float = 300,
    window_width: float = 1500,
) -> np.ndarray:
    """Apply Hounsfield Unit windowing to enhance calcium visibility.

    For calcium scoring, the standard cardiac window is:
        - Center: 300 HU (or use 40 for soft tissue)
        - Width: 1500 HU (or use 400 for soft tissue)

    Args:
        volume: 3D array in Hounsfield Units.
        window_center: Window center in HU.
        window_width: Window width in HU.

    Returns:
        Windowed volume clipped to [0, 1].
    """
    lower = window_center - (window_width / 2)
    upper = window_center + (window_width / 2)

    windowed = np.clip(volume, lower, upper)
    windowed = (windowed - lower) / (upper - lower)

    return windowed.astype(np.float32)


def normalize_hu(
    volume: np.ndarray,
    hu_min: float = -1024,
    hu_max: float = 3071,
) -> np.ndarray:
    """Normalize HU values to [0, 1] range.

    Args:
        volume: 3D array in HU.
        hu_min: Minimum HU (air = -1024).
        hu_max: Maximum HU (dense bone ~ 3071).

    Returns:
        Normalized volume in [0, 1].
    """
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / (hu_max - hu_min)
    return volume.astype(np.float32)


def resample_volume(
    volume: np.ndarray,
    original_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    order: int = 1,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Resample volume to isotropic voxel spacing.

    Args:
        volume: 3D array (D, H, W).
        original_spacing: Original (x, y, z) spacing in mm.
        target_spacing: Target (x, y, z) spacing in mm.
        order: Interpolation order (0=nearest, 1=linear, 3=cubic).

    Returns:
        Tuple of (resampled_volume, new_spacing).
    """
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(tuple(float(s) for s in original_spacing))

    # Calculate new size
    original_size = image.GetSize()
    new_size = [
        int(round(sz * (os / ts)))
        for sz, os, ts in zip(original_size, original_spacing, target_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())

    if order == 0:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    elif order == 1:
        resampler.SetInterpolator(sitk.sitkLinear)
    else:
        resampler.SetInterpolator(sitk.sitkBSpline)

    resampled = resampler.Execute(image)
    output = sitk.GetArrayFromImage(resampled).astype(np.float32)

    return output, target_spacing


def resample_mask(
    mask: np.ndarray,
    original_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Resample a binary mask using nearest-neighbor interpolation.

    Args:
        mask: 3D binary mask (D, H, W).
        original_spacing: Original spacing.
        target_spacing: Target spacing.

    Returns:
        Resampled mask.
    """
    resampled, _ = resample_volume(mask, original_spacing, target_spacing, order=0)
    return (resampled > 0.5).astype(np.float32)


def crop_or_pad_to_size(
    volume: np.ndarray,
    target_size: Tuple[int, int],
    pad_value: float = 0.0,
) -> np.ndarray:
    """Center-crop or pad a volume to the target spatial size.

    Args:
        volume: 3D array (D, H, W).
        target_size: Target (H, W).
        pad_value: Value for padding.

    Returns:
        Cropped/padded volume.
    """
    _, h, w = volume.shape
    th, tw = target_size

    # Height
    if h > th:
        start_h = (h - th) // 2
        volume = volume[:, start_h : start_h + th, :]
    elif h < th:
        pad_h = th - h
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        volume = np.pad(
            volume, ((0, 0), (pad_top, pad_bottom), (0, 0)),
            mode="constant", constant_values=pad_value,
        )

    # Width
    _, h, w = volume.shape
    if w > tw:
        start_w = (w - tw) // 2
        volume = volume[:, :, start_w : start_w + tw]
    elif w < tw:
        pad_w = tw - w
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        volume = np.pad(
            volume, ((0, 0), (0, 0), (pad_left, pad_right)),
            mode="constant", constant_values=pad_value,
        )

    return volume


def extract_cardiac_region(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """Attempt to extract the cardiac region using intensity-based heuristics.

    Uses the anatomy: heart is typically in the center-left of axial slices,
    with higher HU values than surrounding lung tissue.

    Args:
        volume: 3D array in HU (D, H, W).
        mask: Optional corresponding mask.

    Returns:
        Tuple of (cropped_volume, cropped_mask, crop_info).
    """
    # Simple approach: crop to center 70% of each spatial dimension
    _, h, w = volume.shape
    margin_h = int(h * 0.15)
    margin_w = int(w * 0.15)

    cropped = volume[:, margin_h : h - margin_h, margin_w : w - margin_w]

    cropped_mask = None
    if mask is not None:
        cropped_mask = mask[:, margin_h : h - margin_h, margin_w : w - margin_w]

    crop_info = {
        "margin_h": margin_h,
        "margin_w": margin_w,
        "original_size": (h, w),
        "cropped_size": cropped.shape[1:],
    }

    return cropped, cropped_mask, crop_info


def preprocess_scan(
    volume: np.ndarray,
    metadata: Dict,
    config: Dict,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """Full preprocessing pipeline for a single CT scan.

    Pipeline:
        1. Resample to isotropic spacing
        2. Extract cardiac region (optional crop)
        3. Apply HU windowing
        4. Crop/pad to target size

    Args:
        volume: Raw 3D volume in HU.
        metadata: Scan metadata with pixel_spacing and slice_thickness.
        config: Configuration dict.
        mask: Optional annotation mask.

    Returns:
        Tuple of (processed_volume, processed_mask, updated_metadata).
    """
    data_cfg = config["data"]

    # 1. Resample to isotropic spacing
    original_spacing = (
        metadata["pixel_spacing"][0],
        metadata["pixel_spacing"][1],
        metadata["slice_thickness"],
    )
    target_spacing = tuple(data_cfg["voxel_spacing"])

    volume, new_spacing = resample_volume(volume, original_spacing, target_spacing)
    if mask is not None:
        mask = resample_mask(mask, original_spacing, target_spacing)

    # 2. Apply HU windowing
    volume_processed = apply_hu_windowing(
        volume,
        window_center=data_cfg["hu_window_center"],
        window_width=data_cfg["hu_window_width"],
    )

    # 3. Crop/pad to target size
    target_size = tuple(data_cfg["image_size"])
    volume_processed = crop_or_pad_to_size(volume_processed, target_size)
    if mask is not None:
        mask = crop_or_pad_to_size(mask, target_size)

    # Update metadata
    metadata = metadata.copy()
    metadata["pixel_spacing"] = [new_spacing[0], new_spacing[1]]
    metadata["slice_thickness"] = new_spacing[2]
    metadata["preprocessed"] = True
    metadata["shape"] = volume_processed.shape

    return volume_processed, mask, metadata


if __name__ == "__main__":
    """CLI: Preprocess all scans in data/raw and save to data/processed."""
    import os
    from pathlib import Path
    from tqdm import tqdm
    from src.config import get_config
    from src.data.dicom_loader import discover_coca_dataset, load_scan

    config = get_config()
    raw_dir = config["paths"]["data_raw"]
    proc_dir = config["paths"]["data_processed"]
    os.makedirs(proc_dir, exist_ok=True)

    samples = discover_coca_dataset(raw_dir)

    print(f"\n[PREDICT] Preprocessing {len(samples)} scans...")
    for sample in tqdm(samples, desc="Preprocessing"):
        try:
            volume, metadata = load_scan(sample["scan_dir"])
            processed, mask, metadata = preprocess_scan(volume, metadata, config)

            # Save as .npz
            out_path = os.path.join(proc_dir, f"{sample['patient_id']}.npz")
            save_dict = {"volume": processed, "metadata": metadata}
            if mask is not None:
                save_dict["mask"] = mask
            np.savez_compressed(out_path, **save_dict)

        except Exception as e:
            print(f"  [SKIP] {sample['patient_id']}: {e}")

    print(f"[PREDICT] Done. Saved to: {proc_dir}")
