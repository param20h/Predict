"""
PREDICT - Model Factory
Centralized model creation with config-driven selection.
"""

import torch.nn as nn
from typing import Dict, Optional


def get_model(config: Dict) -> nn.Module:
    """Create a segmentation model based on config.

    Args:
        config: Configuration dict with 'model' section.

    Returns:
        Initialized model.

    Supported models:
        - 'unet': Standard U-Net
        - 'attention_unet': U-Net with attention gates
        - 'monai_unet': MONAI's built-in U-Net (requires monai)
    """
    model_cfg = config["model"]
    name = model_cfg["name"]

    kwargs = {
        "in_channels": model_cfg.get("in_channels", 1),
        "out_channels": model_cfg.get("out_channels", 1),
        "features": model_cfg.get("features", [64, 128, 256, 512]),
        "dropout": model_cfg.get("dropout", 0.1),
    }

    if name == "unet":
        from src.models.unet import UNet
        model = UNet(**kwargs)

    elif name == "attention_unet":
        from src.models.attention_unet import AttentionUNet
        model = AttentionUNet(**kwargs)

    elif name == "monai_unet":
        try:
            from monai.networks.nets import UNet as MonaiUNet
            model = MonaiUNet(
                spatial_dims=2,
                in_channels=kwargs["in_channels"],
                out_channels=kwargs["out_channels"],
                channels=kwargs["features"] + [kwargs["features"][-1] * 2],
                strides=[2] * len(kwargs["features"]),
                dropout=kwargs["dropout"],
            )
        except ImportError:
            raise ImportError(
                "MONAI not installed. Install with: pip install monai"
            )

    else:
        raise ValueError(
            f"Unknown model: {name}. "
            f"Choose from: unet, attention_unet, monai_unet"
        )

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[PREDICT] Model: {name}")
    print(f"[PREDICT] Total params: {total_params:,}")
    print(f"[PREDICT] Trainable params: {trainable_params:,}")

    return model
