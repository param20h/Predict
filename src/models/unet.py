"""
PREDICT - U-Net Segmentation Model
Clean, configurable U-Net architecture for binary calcium segmentation.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double convolution block: Conv → BN → ReLU → Conv → BN → ReLU."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.block(x))


class Encoder(nn.Module):
    """U-Net encoder (downsampling path)."""

    def __init__(
        self,
        in_channels: int = 1,
        features: list = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.stages = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev_channels = in_channels
        for feat in features:
            self.stages.append(ConvBlock(prev_channels, feat, dropout))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_channels = feat

    def forward(self, x: torch.Tensor):
        """Returns list of feature maps (skip connections) + pooled outputs."""
        skip_connections = []
        for stage, pool in zip(self.stages, self.pools):
            x = stage(x)
            skip_connections.append(x)
            x = pool(x)
        return x, skip_connections


class Decoder(nn.Module):
    """U-Net decoder (upsampling path with skip connections)."""

    def __init__(
        self,
        features: list = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        features_reversed = list(reversed(features))

        self.upconvs = nn.ModuleList()
        self.stages = nn.ModuleList()

        for i in range(len(features_reversed) - 1):
            in_feat = features_reversed[i]
            out_feat = features_reversed[i + 1]
            self.upconvs.append(
                nn.ConvTranspose2d(in_feat, out_feat, kernel_size=2, stride=2)
            )
            # After concatenation: out_feat (from upconv) + out_feat (from skip) = 2 * out_feat
            self.stages.append(ConvBlock(out_feat * 2, out_feat, dropout))

    def forward(self, x: torch.Tensor, skip_connections: list) -> torch.Tensor:
        """
        Args:
            x: Bottleneck feature map.
            skip_connections: List from encoder (ordered shallow → deep).
        """
        # Reverse skips so they go deep → shallow
        skips = list(reversed(skip_connections))

        for i, (upconv, stage) in enumerate(zip(self.upconvs, self.stages)):
            x = upconv(x)

            skip = skips[i]

            # Handle size mismatch (if spatial dims differ by 1 due to odd sizes)
            if x.shape != skip.shape:
                x = nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=True
                )

            x = torch.cat([skip, x], dim=1)
            x = stage(x)

        return x


class UNet(nn.Module):
    """U-Net for binary segmentation.

    Architecture:
        Encoder (4 down-blocks) → Bottleneck → Decoder (4 up-blocks) → 1x1 conv → Sigmoid

    Args:
        in_channels: Number of input channels (1 for grayscale CT).
        out_channels: Number of output channels (1 for binary segmentation).
        features: List of feature map sizes for encoder stages.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: list = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.encoder = Encoder(in_channels, features, dropout)
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2, dropout)

        # Decoder features include bottleneck
        decoder_features = features + [features[-1] * 2]
        self.decoder = Decoder(decoder_features, dropout)

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, 1, H, W).

        Returns:
            Logits tensor (B, 1, H, W). Apply sigmoid for probabilities.
        """
        x, skips = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x, skips)
        x = self.final_conv(x)
        return x

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Forward pass with sigmoid + thresholding.

        Returns:
            Binary mask (B, 1, H, W).
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > threshold).float()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    """Smoke test: verify model forward pass with random input."""
    model = UNet(in_channels=1, out_channels=1, features=[64, 128, 256, 512])
    print(f"[PREDICT] U-Net parameters: {count_parameters(model):,}")

    x = torch.randn(2, 1, 512, 512)
    out = model(x)
    print(f"[PREDICT] Input: {x.shape} → Output: {out.shape}")
    assert out.shape == (2, 1, 512, 512), f"Shape mismatch: {out.shape}"
    print("[PREDICT] ✓ U-Net forward pass OK")
