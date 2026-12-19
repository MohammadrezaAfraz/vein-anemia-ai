"""Lightweight U-Net architecture for hand-vein segmentation.

Designed to run on CPU for the research/educational demo. Takes a 3-channel
DSP tensor [flat_field, clahe, frangi] and outputs a single-channel vessel
probability map (256x256).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) x 2."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downsampling with maxpool then double conv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """Upsampling (bilinear) then double conv with skip connection."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad x1 to match x2 size (handles odd dimensions)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1x1 convolution to produce output channels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """Lightweight U-Net for vessel segmentation.

    Args:
        n_channels: Number of input channels (default 3 for DSP tensor).
        n_classes: Number of output channels (default 1 for binary mask).
        base_filters: Number of filters in the first layer (default 32).
        bilinear: Use bilinear upsampling instead of transposed conv.
    """

    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 1,
        base_filters: int = 32,
        bilinear: bool = True,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, base_filters)
        self.down1 = Down(base_filters, base_filters * 2)
        self.down2 = Down(base_filters * 2, base_filters * 4)
        self.down3 = Down(base_filters * 4, base_filters * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_filters * 8, base_filters * 16 // factor)
        self.up1 = Up(base_filters * 16, base_filters * 8 // factor, bilinear)
        self.up2 = Up(base_filters * 8, base_filters * 4 // factor, bilinear)
        self.up3 = Up(base_filters * 4, base_filters * 2 // factor, bilinear)
        self.up4 = Up(base_filters * 2, base_filters, bilinear)
        self.outc = OutConv(base_filters, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


def create_unet(
    n_channels: int = 3,
    n_classes: int = 1,
    base_filters: int = 32,
    pretrained: bool = False,
    checkpoint_path: str | None = None,
    device: str = "cpu",
) -> UNet:
    """Factory to create and optionally load a U-Net.

    Args:
        n_channels: Input channels.
        n_classes: Output channels.
        base_filters: Base filter count.
        pretrained: If True and checkpoint_path is given, load weights.
        checkpoint_path: Path to .pt / .pth state dict.
        device: Torch device string.

    Returns:
        UNet model in eval mode on the requested device.
    """
    model = UNet(
        n_channels=n_channels,
        n_classes=n_classes,
        base_filters=base_filters,
    )
    model.to(device)
    model.eval()

    if pretrained and checkpoint_path:
        import os
        from pathlib import Path
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            state = torch.load(ckpt, map_location=device)
            # Support raw state_dict or wrapped {"model": ...}
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            model.load_state_dict(state)
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    return model