"""
PREDICT - Unit Tests
Tests for preprocessing, metrics, Agatston scoring, and model forward pass.
"""

import numpy as np
import pytest
import torch


class TestPreprocessing:
    """Tests for the preprocessing module."""

    def test_hu_windowing_range(self):
        """HU windowing should produce values in [0, 1]."""
        from src.data.preprocessing import apply_hu_windowing

        volume = np.random.uniform(-1024, 3071, (10, 64, 64)).astype(np.float32)
        windowed = apply_hu_windowing(volume, window_center=300, window_width=1500)

        assert windowed.min() >= 0.0, f"Min value {windowed.min()} < 0"
        assert windowed.max() <= 1.0, f"Max value {windowed.max()} > 1"
        assert windowed.dtype == np.float32

    def test_normalize_hu(self):
        """Normalization should map HU range to [0, 1]."""
        from src.data.preprocessing import normalize_hu

        volume = np.array([-1024, 0, 3071], dtype=np.float32)
        normalized = normalize_hu(volume)

        assert abs(normalized[0] - 0.0) < 1e-5, "Min HU should map to ~0"
        assert abs(normalized[-1] - 1.0) < 1e-5, "Max HU should map to ~1"

    def test_crop_or_pad_larger(self):
        """Crop larger volume to target size."""
        from src.data.preprocessing import crop_or_pad_to_size

        volume = np.random.rand(5, 600, 600).astype(np.float32)
        result = crop_or_pad_to_size(volume, target_size=(512, 512))

        assert result.shape == (5, 512, 512)

    def test_crop_or_pad_smaller(self):
        """Pad smaller volume to target size."""
        from src.data.preprocessing import crop_or_pad_to_size

        volume = np.random.rand(5, 256, 256).astype(np.float32)
        result = crop_or_pad_to_size(volume, target_size=(512, 512))

        assert result.shape == (5, 512, 512)


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_dice_perfect_overlap(self):
        """Dice of identical masks should be ~1.0."""
        from src.evaluation.metrics import dice_coefficient

        mask = torch.ones(2, 1, 64, 64)
        score = dice_coefficient(mask, mask)
        assert abs(score - 1.0) < 0.01, f"Perfect overlap Dice should be ~1.0, got {score}"

    def test_dice_no_overlap(self):
        """Dice of non-overlapping masks should be ~0.0."""
        from src.evaluation.metrics import dice_coefficient

        pred = torch.zeros(2, 1, 64, 64)
        pred[:, :, :32, :32] = 1
        target = torch.zeros(2, 1, 64, 64)
        target[:, :, 32:, 32:] = 1

        score = dice_coefficient(pred, target)
        assert score < 0.01, f"No overlap Dice should be ~0.0, got {score}"

    def test_dice_empty_masks(self):
        """Dice of two empty masks should be ~1.0 (smooth factor)."""
        from src.evaluation.metrics import dice_coefficient

        empty = torch.zeros(2, 1, 64, 64)
        score = dice_coefficient(empty, empty)
        assert score > 0.9, f"Empty masks Dice should be ~1.0, got {score}"

    def test_iou_perfect(self):
        """IoU of identical masks should be ~1.0."""
        from src.evaluation.metrics import iou_score

        mask = torch.ones(2, 1, 64, 64)
        score = iou_score(mask, mask)
        assert abs(score - 1.0) < 0.01

    def test_precision_recall(self):
        """Precision and recall sanity checks."""
        from src.evaluation.metrics import precision_score, recall_score

        # All predictions correct
        mask = torch.ones(1, 1, 64, 64)
        assert precision_score(mask, mask) > 0.99
        assert recall_score(mask, mask) > 0.99

    def test_compute_all_metrics(self):
        """compute_metrics should return all expected keys."""
        from src.evaluation.metrics import compute_metrics

        pred = torch.randint(0, 2, (2, 1, 64, 64)).float()
        target = torch.randint(0, 2, (2, 1, 64, 64)).float()

        metrics = compute_metrics(pred, target)
        expected_keys = {"dice", "iou", "precision", "recall", "volume_similarity"}
        assert expected_keys.issubset(set(metrics.keys()))


class TestAgatston:
    """Tests for Agatston score calculation."""

    def test_no_calcium(self):
        """Score should be 0 with no calcium."""
        from src.clinical.agatston import compute_agatston_score_slice

        hu_slice = np.zeros((512, 512), dtype=np.float32)
        mask = np.zeros((512, 512), dtype=np.float32)

        result = compute_agatston_score_slice(hu_slice, mask, pixel_spacing=(0.5, 0.5))
        assert result["score"] == 0.0
        assert result["num_lesions"] == 0

    def test_single_lesion_scoring(self):
        """Test scoring with a single known lesion."""
        from src.clinical.agatston import compute_agatston_score_slice

        hu_slice = np.zeros((512, 512), dtype=np.float32)
        # 10x10 patch at 250 HU → weight 2, area = 10*10 * 0.5*0.5 = 25 mm²
        hu_slice[100:110, 100:110] = 250

        mask = np.zeros((512, 512), dtype=np.float32)
        mask[100:110, 100:110] = 1

        result = compute_agatston_score_slice(
            hu_slice, mask, pixel_spacing=(0.5, 0.5)
        )

        assert result["num_lesions"] == 1
        assert result["score"] == 25.0 * 2  # area × weight

    def test_density_weights(self):
        """Verify density weight assignment."""
        from src.clinical.agatston import get_density_weight

        assert get_density_weight(100) == 0  # Below threshold
        assert get_density_weight(150) == 1  # 130-199
        assert get_density_weight(250) == 2  # 200-299
        assert get_density_weight(350) == 3  # 300-399
        assert get_density_weight(500) == 4  # ≥400

    def test_volume_score(self):
        """Volume scoring should sum per-slice scores."""
        from src.clinical.agatston import compute_agatston_score_volume

        # 3 slices, calcium on slice 1 only
        hu_vol = np.zeros((3, 64, 64), dtype=np.float32)
        hu_vol[1, 10:20, 10:20] = 300  # weight 3

        mask = np.zeros((3, 64, 64), dtype=np.float32)
        mask[1, 10:20, 10:20] = 1

        result = compute_agatston_score_volume(
            hu_vol, mask, pixel_spacing=(1.0, 1.0), slice_thickness=3.0,
        )

        assert result["total_score"] > 0
        assert result["total_lesions"] >= 1
        assert result["num_slices_with_calcium"] == 1


class TestRiskStratification:
    """Tests for risk classification."""

    def test_minimal_risk(self):
        from src.clinical.risk_stratification import classify_risk
        assert classify_risk(0)["category"] == "minimal"

    def test_mild_risk(self):
        from src.clinical.risk_stratification import classify_risk
        assert classify_risk(50)["category"] == "mild"

    def test_moderate_risk(self):
        from src.clinical.risk_stratification import classify_risk
        assert classify_risk(250)["category"] == "moderate"

    def test_severe_risk(self):
        from src.clinical.risk_stratification import classify_risk
        assert classify_risk(500)["category"] == "severe"

    def test_clinical_report(self):
        from src.clinical.risk_stratification import generate_clinical_report
        report = generate_clinical_report(150, calcium_volume_mm3=120, num_lesions=5)
        assert "Moderate Risk" in report
        assert "150" in report


class TestModels:
    """Tests for model forward passes."""

    def test_unet_forward(self):
        """U-Net should produce same spatial dims as input."""
        from src.models.unet import UNet

        model = UNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256])
        x = torch.randn(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 1, 256, 256)

    def test_attention_unet_forward(self):
        """Attention U-Net should produce same spatial dims as input."""
        from src.models.attention_unet import AttentionUNet

        model = AttentionUNet(in_channels=1, out_channels=1, features=[32, 64, 128, 256])
        x = torch.randn(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 1, 256, 256)

    def test_unet_predict(self):
        """predict() should return binary mask."""
        from src.models.unet import UNet

        model = UNet(in_channels=1, out_channels=1, features=[32, 64])
        x = torch.randn(1, 1, 64, 64)
        pred = model.predict(x)

        unique_vals = torch.unique(pred)
        assert all(v in [0.0, 1.0] for v in unique_vals.tolist())


class TestLosses:
    """Tests for loss functions."""

    def test_dice_loss_perfect(self):
        """Dice loss should be ~0 for perfect predictions."""
        from src.models.losses import DiceLoss

        loss_fn = DiceLoss()
        target = torch.ones(2, 1, 64, 64)
        logits = torch.ones(2, 1, 64, 64) * 10  # High logits → sigmoid ≈ 1
        loss = loss_fn(logits, target)
        assert loss.item() < 0.05

    def test_bce_dice_loss(self):
        """BCE+Dice loss should return a scalar."""
        from src.models.losses import BCEDiceLoss

        loss_fn = BCEDiceLoss()
        logits = torch.randn(2, 1, 64, 64)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float()
        loss = loss_fn(logits, target)
        assert loss.dim() == 0  # Scalar

    def test_get_loss_function(self):
        """Factory should return correct loss types."""
        from src.models.losses import get_loss_function

        for name in ["dice", "bce_dice", "focal", "tversky"]:
            loss_fn = get_loss_function(name)
            assert loss_fn is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
