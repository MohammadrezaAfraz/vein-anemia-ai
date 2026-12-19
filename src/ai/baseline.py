"""OpenCV-based baseline vessel segmentation for comparison with U-Net.

Uses a combination of Frangi/Gabor response and adaptive thresholding
inside the hand ROI to produce a binary vessel mask without deep learning.
"""

from __future__ import annotations

import cv2
import numpy as np


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if num_labels <= 1:
        return mask
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest_idx, 255, 0).astype(np.uint8)


def opencv_baseline_mask(
    flat_field: np.ndarray,
    clahe: np.ndarray,
    frangi: np.ndarray,
    roi_mask: np.ndarray,
    clahe_weight: float = 0.5,
    frangi_weight: float = 0.5,
) -> np.ndarray:
    """Produce a binary vessel mask using classical OpenCV operators.

    Combines CLAHE-enhanced darkness with Frangi vesselness, restricted to
    the ROI mask. Returns uint8 {0, 255}.
    """
    if flat_field is None or clahe is None or frangi is None or roi_mask is None:
        raise ValueError("All inputs (flat_field, clahe, frangi, roi_mask) required")

    # Normalize inputs to [0, 1] float
    ff = flat_field.astype(np.float32) / 255.0
    cl = clahe.astype(np.float32) / 255.0
    fr = frangi.astype(np.float32) / 255.0
    roi = (roi_mask > 0).astype(np.uint8)

    # Dark vessel signal: low intensity in flat_field + high CLAHE local contrast
    dark_signal = 1.0 - ff  # darker = higher vessel probability
    vessel_signal = clahe_weight * cl + frangi_weight * fr
    combined = 0.5 * dark_signal + 0.5 * vessel_signal

    # Restrict to ROI
    combined = combined * roi

    # Adaptive threshold on the combined signal
    combined_u8 = np.clip(combined * 255, 0, 255).astype(np.uint8)
    # Otsu within ROI
    roi_pixels = combined_u8[roi > 0]
    if roi_pixels.size == 0:
        return np.zeros_like(combined_u8)

    _, thresh = cv2.threshold(
        combined_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological cleanup: close small gaps, then open to remove speckles
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_k)

    # Keep largest component inside ROI
    cleaned = cleaned * roi
    result = _largest_component(cleaned)
    return result


def adaptive_threshold_baseline(
    gray: np.ndarray,
    roi_mask: np.ndarray,
    block_size: int = 31,
    c: float = 10.0,
) -> np.ndarray:
    """Simple adaptive-threshold baseline (fast, no Frangi)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8)
    roi = (roi_mask > 0).astype(np.uint8) if roi_mask is not None else None

    # Adaptive threshold (dark vessels on lighter skin)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c
    )
    if roi is not None:
        thresh = thresh * roi

    # Clean up
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k, iterations=1)
    thresh = _largest_component(thresh)
    return thresh