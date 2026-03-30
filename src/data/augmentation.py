"""
PREDICT - Medical Image Augmentation
Augmentations that preserve anatomical validity for cardiac CT slices.
"""

import numpy as np
from typing import Dict, Optional


class Compose:
    """Compose multiple transforms."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        for t in self.transforms:
            sample = t(sample)
        return sample


class RandomHorizontalFlip:
    """Random horizontal flip (anatomically valid for axial CT slices)."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            sample["image"] = np.flip(sample["image"], axis=1).copy()
            sample["mask"] = np.flip(sample["mask"], axis=1).copy()
        return sample


class RandomRotation:
    """Random rotation within a small angle range.

    Only small rotations are anatomically valid for medical images.
    """

    def __init__(self, max_angle: float = 15.0, p: float = 0.5):
        self.max_angle = max_angle
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            import cv2

            angle = np.random.uniform(-self.max_angle, self.max_angle)
            h, w = sample["image"].shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            sample["image"] = cv2.warpAffine(
                sample["image"], M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            sample["mask"] = cv2.warpAffine(
                sample["mask"], M, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        return sample


class RandomIntensityShift:
    """Random additive intensity shift (simulates scanner variation)."""

    def __init__(self, max_shift: float = 0.1, p: float = 0.5):
        self.max_shift = max_shift
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            shift = np.random.uniform(-self.max_shift, self.max_shift)
            sample["image"] = np.clip(sample["image"] + shift, 0, 1).astype(np.float32)
        return sample


class RandomIntensityScale:
    """Random multiplicative intensity scaling."""

    def __init__(self, scale_range: tuple = (0.9, 1.1), p: float = 0.5):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            scale = np.random.uniform(*self.scale_range)
            sample["image"] = np.clip(sample["image"] * scale, 0, 1).astype(np.float32)
        return sample


class RandomGaussianNoise:
    """Add Gaussian noise (simulates acquisition noise)."""

    def __init__(self, std: float = 0.02, p: float = 0.3):
        self.std = std
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            noise = np.random.normal(0, self.std, sample["image"].shape).astype(np.float32)
            sample["image"] = np.clip(sample["image"] + noise, 0, 1).astype(np.float32)
        return sample


class RandomCrop:
    """Random crop with padding if needed."""

    def __init__(self, crop_size: tuple = (448, 448), p: float = 0.5):
        self.crop_size = crop_size
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            h, w = sample["image"].shape[:2]
            ch, cw = self.crop_size

            if h >= ch and w >= cw:
                top = np.random.randint(0, h - ch + 1)
                left = np.random.randint(0, w - cw + 1)
                sample["image"] = sample["image"][top : top + ch, left : left + cw]
                sample["mask"] = sample["mask"][top : top + ch, left : left + cw]

        return sample


class ElasticDeformation:
    """Elastic deformation for data augmentation.

    Uses a simplified grid-based approach for speed.
    """

    def __init__(self, alpha: float = 15.0, sigma: float = 3.0, p: float = 0.3):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if np.random.random() < self.p:
            import cv2
            from scipy.ndimage import gaussian_filter

            h, w = sample["image"].shape[:2]

            # Generate random displacement fields
            dx = gaussian_filter(
                np.random.randn(h, w).astype(np.float32), self.sigma
            ) * self.alpha
            dy = gaussian_filter(
                np.random.randn(h, w).astype(np.float32), self.sigma
            ) * self.alpha

            x, y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = (x + dx).astype(np.float32)
            map_y = (y + dy).astype(np.float32)

            sample["image"] = cv2.remap(
                sample["image"], map_x, map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            sample["mask"] = cv2.remap(
                sample["mask"], map_x, map_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        return sample


def get_train_transforms(config: Optional[Dict] = None) -> Compose:
    """Get the standard training augmentation pipeline.

    All augmentations are medical-image-safe:
        - No color jitter (grayscale)
        - No vertical flip (anatomically invalid)
        - Small rotation range only
        - Subtle intensity variations
    """
    return Compose([
        RandomHorizontalFlip(p=0.5),
        RandomRotation(max_angle=15.0, p=0.5),
        RandomIntensityShift(max_shift=0.08, p=0.4),
        RandomIntensityScale(scale_range=(0.9, 1.1), p=0.4),
        RandomGaussianNoise(std=0.02, p=0.3),
        ElasticDeformation(alpha=12.0, sigma=3.0, p=0.3),
    ])


def get_val_transforms(config: Optional[Dict] = None) -> None:
    """No augmentation for validation/test — return None."""
    return None
