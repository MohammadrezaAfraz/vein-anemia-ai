"""Segmentation metrics: Dice, IoU, precision, recall, F1, pixel accuracy."""

from __future__ import annotations

import numpy as np


def _to_binary(mask: np.ndarray, threshold: float = 127.0) -> np.ndarray:
    return (mask > threshold).astype(np.uint8)


def dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Sorensen-Dice coefficient between two binary masks."""
    p = _to_binary(pred)
    t = _to_binary(target)
    intersection = np.logical_and(p, t).sum()
    return float((2.0 * intersection + smooth) / (p.sum() + t.sum() + smooth))


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Intersection over Union (Jaccard index)."""
    p = _to_binary(pred)
    t = _to_binary(target)
    intersection = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    if union == 0:
        return 1.0
    return float((intersection + smooth) / (union + smooth))


def precision_recall_f1(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1 for binary vessel masks."""
    p = _to_binary(pred)
    t = _to_binary(target)
    tp = int(np.logical_and(p == 1, t == 1).sum())
    fp = int(np.logical_and(p == 1, t == 0).sum())
    fn = int(np.logical_and(p == 0, t == 1).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Overall pixel-wise accuracy."""
    p = _to_binary(pred)
    t = _to_binary(target)
    return float(np.mean(p == t))


def confusion_matrix(pred: np.ndarray, target: np.ndarray) -> dict[str, int]:
    """Return TP, FP, TN, FN counts."""
    p = _to_binary(pred)
    t = _to_binary(target)
    return {
        "tp": int(np.logical_and(p == 1, t == 1).sum()),
        "fp": int(np.logical_and(p == 1, t == 0).sum()),
        "tn": int(np.logical_and(p == 0, t == 0).sum()),
        "fn": int(np.logical_and(p == 0, t == 1).sum()),
    }


def evaluate_mask(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Aggregate all metrics into a single dict."""
    pr = precision_recall_f1(pred, target)
    return {
        "dice": dice_coefficient(pred, target),
        "iou": iou_score(pred, target),
        "precision": pr["precision"],
        "recall": pr["recall"],
        "f1": pr["f1"],
        "pixel_accuracy": pixel_accuracy(pred, target),
    }