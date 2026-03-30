"""
PREDICT - PyTorch Dataset for CAC Segmentation
Supports loading preprocessed .npz files and raw DICOM with on-the-fly preprocessing.
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class CACDataset(Dataset):
    """PyTorch Dataset for Coronary Artery Calcium segmentation.

    Supports two modes:
        1. Preprocessed: Load from .npz files (fast, recommended for training).
        2. Raw: Load DICOM/NIfTI on-the-fly with preprocessing (slow, good for inference).

    Each sample is a 2D axial slice (not full 3D volume) for memory efficiency.
    """

    def __init__(
        self,
        data_dir: str,
        mode: str = "preprocessed",
        transform: Optional[Callable] = None,
        config: Optional[Dict] = None,
        max_slices_per_volume: Optional[int] = None,
    ):
        """
        Args:
            data_dir: Directory containing .npz files (preprocessed) or scan dirs.
            mode: 'preprocessed' or 'raw'.
            transform: Optional augmentation transforms.
            config: Configuration dict.
            max_slices_per_volume: Limit slices per volume (for quick testing).
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.transform = transform
        self.config = config
        self.max_slices_per_volume = max_slices_per_volume

        # Build index: (volume_path, slice_idx) for each sample
        self.samples = self._build_index()

        # Cache for loaded volumes (keeps last N volumes in memory)
        self._cache = {}
        self._cache_max = 5

    def _build_index(self) -> List[Tuple[str, int]]:
        """Build a flat index of (volume_path, slice_index) tuples."""
        samples = []

        if self.mode == "preprocessed":
            npz_files = sorted(self.data_dir.glob("*.npz"))
            for npz_path in npz_files:
                # Load just to get the number of slices
                try:
                    with np.load(str(npz_path), allow_pickle=True) as data:
                        num_slices = data["volume"].shape[0]
                except Exception:
                    continue

                max_s = self.max_slices_per_volume or num_slices
                for i in range(min(num_slices, max_s)):
                    samples.append((str(npz_path), i))
        else:
            # Raw mode — would need scan discovery
            raise NotImplementedError(
                "Raw mode requires preprocessing first. "
                "Run: python -m src.data.preprocessing"
            )

        return samples

    def _load_volume(self, path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load and cache a volume from .npz file."""
        if path in self._cache:
            return self._cache[path]

        data = np.load(path, allow_pickle=True)
        volume = data["volume"].astype(np.float32)
        mask = data.get("mask", None)
        if mask is not None:
            mask = mask.astype(np.float32)

        # Manage cache size
        if len(self._cache) >= self._cache_max:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[path] = (volume, mask)
        return volume, mask

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single 2D slice sample.

        Returns:
            Dict with keys:
                - 'image': (1, H, W) float tensor
                - 'mask': (1, H, W) float tensor (or zeros if no annotation)
                - 'patient_id': str
                - 'slice_idx': int
        """
        vol_path, slice_idx = self.samples[idx]
        volume, mask = self._load_volume(vol_path)

        # Extract 2D slice
        image = volume[slice_idx]  # (H, W)
        if mask is not None:
            mask_slice = mask[slice_idx]  # (H, W)
        else:
            mask_slice = np.zeros_like(image)

        # Apply augmentation transforms
        if self.transform is not None:
            transformed = self.transform({"image": image, "mask": mask_slice})
            image = transformed["image"]
            mask_slice = transformed["mask"]

        # Convert to tensors: add channel dimension → (1, H, W)
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask_slice).unsqueeze(0).float()

        # Patient ID from filename
        patient_id = Path(vol_path).stem

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "patient_id": patient_id,
            "slice_idx": slice_idx,
        }


def create_data_splits(
    data_dir: str,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split data into train/val/test at the PATIENT level (no data leakage).

    Args:
        data_dir: Directory with .npz files.
        val_split: Fraction for validation.
        test_split: Fraction for test.
        seed: Random seed.

    Returns:
        Dict with 'train', 'val', 'test' lists of file paths.
    """
    from sklearn.model_selection import train_test_split

    data_dir = Path(data_dir)
    all_files = sorted([str(f) for f in data_dir.glob("*.npz")])

    if len(all_files) == 0:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    # Split: first separate test, then split remaining into train/val
    train_val_files, test_files = train_test_split(
        all_files, test_size=test_split, random_state=seed,
    )
    relative_val = val_split / (1 - test_split)
    train_files, val_files = train_test_split(
        train_val_files, test_size=relative_val, random_state=seed,
    )

    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files,
    }

    print(f"[PREDICT] Data splits — Train: {len(train_files)}, "
          f"Val: {len(val_files)}, Test: {len(test_files)}")

    return splits


def get_dataloaders(
    config: Dict,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
) -> Dict[str, DataLoader]:
    """Create train/val/test DataLoaders.

    Args:
        config: Configuration dict.
        train_transform: Augmentation for training.
        val_transform: Transform for validation/test (usually None).

    Returns:
        Dict of DataLoaders keyed by 'train', 'val', 'test'.
    """
    data_cfg = config["data"]
    proc_dir = config["paths"]["data_processed"]

    splits = create_data_splits(
        proc_dir,
        val_split=data_cfg["val_split"],
        test_split=data_cfg["test_split"],
        seed=config["training"]["seed"],
    )

    loaders = {}
    for split_name, file_list in splits.items():
        # Create a temporary directory view for each split
        transform = train_transform if split_name == "train" else val_transform

        dataset = CACDataset(
            data_dir=proc_dir,
            mode="preprocessed",
            transform=transform,
            config=config,
        )

        # Filter samples to only include files in this split
        dataset.samples = [
            (path, idx) for path, idx in dataset.samples
            if path in file_list
        ]

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=data_cfg.get("batch_size", config["training"]["batch_size"]),
            shuffle=(split_name == "train"),
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
            drop_last=(split_name == "train"),
        )

    return loaders
