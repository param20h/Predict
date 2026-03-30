"""
PREDICT - Attention U-Net
U-Net with attention gates at skip connections for focused calcium detection.

Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas" (2018)
"""

import torch
import torch.nn as nn

from src.models.unet import ConvBlock, count_parameters


class AttentionGate(nn.Module):
    """Attention gate for skip connections.

    Learns to suppress irrelevant regions and focus on calcium structures.

    Args:
        gate_channels: Channels from decoder (gating signal).
        skip_channels: Channels from encoder (skip connection).
        inter_channels: Intermediate channels for attention computation.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int):
        super().__init__()

        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )

        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gate: Gating signal from decoder (lower resolution).
            skip: Skip connection from encoder (higher resolution).

        Returns:
            Attention-weighted skip connection.
        """
        # Upsample gate to match skip spatial size
        gate_up = nn.functional.interpolate(
            gate, size=skip.shape[2:], mode="bilinear", align_corners=True
        )

        g = self.W_gate(gate_up)
        s = self.W_skip(skip)

        # Additive attention
        attention = self.relu(g + s)
        attention = self.psi(attention)

        return skip * attention


class AttentionUNet(nn.Module):
    """U-Net with Attention Gates for medical image segmentation.

    Same encoder-decoder structure as standard U-Net, but with attention
    gates at each skip connection to focus on relevant regions.

    Args:
        in_channels: Input channels (1 for CT).
        out_channels: Output channels (1 for binary segmentation).
        features: Feature map sizes per encoder stage.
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

        # --- Encoder ---
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev_ch = in_channels
        for feat in features:
            self.encoders.append(ConvBlock(prev_ch, feat, dropout))
            self.pools.append(nn.MaxPool2d(2))
            prev_ch = feat

        # --- Bottleneck ---
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2, dropout)

        # --- Decoder with Attention ---
        self.upconvs = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()

        decoder_features = [features[-1] * 2] + list(reversed(features))

        for i in range(len(features)):
            in_feat = decoder_features[i]
            out_feat = decoder_features[i + 1]

            self.upconvs.append(
                nn.ConvTranspose2d(in_feat, out_feat, kernel_size=2, stride=2)
            )
            self.attention_gates.append(
                AttentionGate(
                    gate_channels=in_feat,
                    skip_channels=out_feat,
                    inter_channels=out_feat // 2,
                )
            )
            self.decoders.append(
                ConvBlock(out_feat * 2, out_feat, dropout)
            )

        # --- Output ---
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) input tensor.

        Returns:
            (B, 1, H, W) logits.
        """
        # Encode
        skip_connections = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skip_connections.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decode with attention
        skips_reversed = list(reversed(skip_connections))
        gate = x  # Initial gate is bottleneck output

        for i, (upconv, attn_gate, decoder) in enumerate(
            zip(self.upconvs, self.attention_gates, self.decoders)
        ):
            x = upconv(x)

            # Apply attention gate
            skip = skips_reversed[i]
            skip_attended = attn_gate(gate=gate, skip=skip)

            # Handle size mismatch
            if x.shape[2:] != skip_attended.shape[2:]:
                x = nn.functional.interpolate(
                    x, size=skip_attended.shape[2:], mode="bilinear", align_corners=True
                )

            x = torch.cat([skip_attended, x], dim=1)
            x = decoder(x)
            gate = x  # Update gate for next level

        return self.final_conv(x)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Forward + sigmoid + threshold."""
        logits = self.forward(x)
        return (torch.sigmoid(logits) > threshold).float()


if __name__ == "__main__":
    """Smoke test."""
    model = AttentionUNet(in_channels=1, out_channels=1, features=[64, 128, 256, 512])
    print(f"[PREDICT] Attention U-Net parameters: {count_parameters(model):,}")

    x = torch.randn(2, 1, 512, 512)
    out = model(x)
    print(f"[PREDICT] Input: {x.shape} → Output: {out.shape}")
    assert out.shape == (2, 1, 512, 512), f"Shape mismatch: {out.shape}"
    print("[PREDICT] ✓ Attention U-Net forward pass OK")
