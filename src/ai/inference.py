"""Inference helpers for the U-Net vessel segmentation model."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from src.ai.model import create_unet
try:
    from src.backend.config import UNET_INPUT_CHANNELS, UNET_OUTPUT_CHANNELS, UNET_BASE_FILTERS
except ImportError:  # pragma: no cover
    UNET_INPUT_CHANNELS = 3
    UNET_OUTPUT_CHANNELS = 1
    UNET_BASE_FILTERS = 32


def load_unet(
    checkpoint_path: Optional[Path] = None,
    device: str = "cpu",
) -> Tuple[Optional[torch.nn.Module], bool]:
    """Load the U-Net model for inference.

    Returns:
        (model, ready). ready is False if torch is unavailable or no
        checkpoint exists and we cannot initialize meaningfully.
    """
    try:
        model = create_unet(
            n_channels=UNET_INPUT_CHANNELS,
            n_classes=UNET_OUTPUT_CHANNELS,
            base_filters=UNET_BASE_FILTERS,
            pretrained=bool(checkpoint_path),
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
            device=device,
        )
        return model, True
    except Exception:
        return None, False


def preprocess_tensor(tensor_3ch: np.ndarray) -> torch.Tensor:
    """Convert a 256x256x3 uint8 DSP tensor to a normalized torch batch."""
    if tensor_3ch.ndim != 3 or tensor_3ch.shape[-1] != 3:
        raise ValueError(f"Expected (H, W, 3) tensor, got {tensor_3ch.shape}")
    x = tensor_3ch.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    x = np.expand_dims(x, axis=0)   # CHW -> BCHW
    return torch.from_numpy(x)


def segment_vein(
    model: torch.nn.Module,
    tensor_3ch: np.ndarray,
    device: str = "cpu",
    threshold: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Run U-Net inference on a DSP tensor.

    Args:
        model: Loaded U-Net in eval mode.
        tensor_3ch: (256, 256, 3) uint8 DSP tensor.
        device: Torch device.
        threshold: Probability threshold for binarization.

    Returns:
        (mask_uint8_0_255, mean_confidence)
    """
    model.eval()
    x = preprocess_tensor(tensor_3ch).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()  # (H, W)

    mean_confidence = float(probs.mean())
    mask = (probs >= threshold).astype(np.uint8) * 255
    return mask, mean_confidence