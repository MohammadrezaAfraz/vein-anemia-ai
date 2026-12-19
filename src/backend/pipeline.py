"""End-to-end DSP + AI pipeline orchestrator.

Combines the existing DSP layer (src/dsp/) with the AI layer (src/ai/)
to process NIR hand-vein images end-to-end:
  image -> quality gate -> DSP enhancement -> AI segmentation -> mask + report
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np

try:
    # Package import (when run as module)
    from src.dsp.noise_sim import load_standard_gray
    from src.dsp.quality_gate import evaluate_quality
    from src.dsp.enhance import enhance_for_ai
    from src.ai.inference import load_unet, segment_vein
    from src.ai.baseline import opencv_baseline_mask
except ImportError:  # pragma: no cover - fallback for direct script execution
    from dsp.noise_sim import load_standard_gray
    from dsp.quality_gate import evaluate_quality
    from dsp.enhance import enhance_for_ai
    from ai.inference import load_unet, segment_vein
    from ai.baseline import opencv_baseline_mask


@dataclass
class PipelineResult:
    """Container for the full pipeline output."""
    status: str                     # PASS / WARN / REJECT
    quality_score: float
    quality_reasons: list[str]
    quality_metrics: Dict[str, Any]

    hand_mask: Optional[np.ndarray] = None
    roi_mask: Optional[np.ndarray] = None
    tensor_3ch: Optional[np.ndarray] = None
    denoised: Optional[np.ndarray] = None
    flat_field: Optional[np.ndarray] = None
    clahe: Optional[np.ndarray] = None
    frangi: Optional[np.ndarray] = None
    gabor: Optional[np.ndarray] = None

    ai_mask: Optional[np.ndarray] = None
    ai_confidence: Optional[float] = None
    baseline_mask: Optional[np.ndarray] = None
    dice_vs_baseline: Optional[float] = None
    latency_ms: Dict[str, float] = None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        # Convert numpy arrays to base64-free summary (arrays handled separately by API)
        for key in ("hand_mask", "roi_mask", "tensor_3ch", "denoised",
                    "flat_field", "clahe", "frangi", "gabor",
                    "ai_mask", "baseline_mask"):
            arr = out.get(key)
            out[key] = None if arr is None else {
                "shape": arr.shape,
                "dtype": str(arr.dtype),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
            }
        return out


class VeinPipeline:
    """Orchestrates quality gate -> DSP enhancement -> AI segmentation."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        use_ai: bool = True,
        unet_checkpoint: Optional[Path] = None,
        denoise_method: str = "median_bilateral",
        vessel_channel: str = "frangi",
        include_gabor: bool = False,
    ) -> None:
        self.image_size = image_size
        self.use_ai = use_ai
        self.unet_checkpoint = unet_checkpoint
        self.denoise_method = denoise_method
        self.vessel_channel = vessel_channel
        self.include_gabor = include_gabor

        self._unet = None
        self._unet_ready = False

        if use_ai:
            self._load_unet()

    def _load_unet(self) -> None:
        """Lazy-load the U-Net model if a checkpoint exists."""
        try:
            self._unet, self._unet_ready = load_unet(
                checkpoint_path=self.unet_checkpoint
            )
        except Exception:
            self._unet = None
            self._unet_ready = False

    def run(
        self,
        image: np.ndarray,
        image_name: str = "input",
    ) -> PipelineResult:
        """Run the full pipeline on a grayscale or BGR image.

        Args:
            image: Input image (HxW or HxWx3 BGR).
            image_name: Human-readable name for logging.

        Returns:
            PipelineResult with all intermediate and final outputs.
        """
        import time

        timings: Dict[str, float] = {}

        # ------------------------------------------------------------------
        # 1. Normalize input to grayscale 256x256
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        if (gray.shape[1], gray.shape[0]) != self.image_size:
            gray = cv2.resize(gray, self.image_size, interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.uint8)
        timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

        # ------------------------------------------------------------------
        # 2. Quality Gate
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        quality = evaluate_quality(gray, size=self.image_size)
        timings["quality_gate_ms"] = (time.perf_counter() - t0) * 1000.0

        status = quality["status"]
        score = quality["score"]
        reasons = quality["reasons"]

        # ------------------------------------------------------------------
        # 3. DSP Enhancement (runs regardless of quality, but we note it)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        dsp = enhance_for_ai(
            gray,
            size=self.image_size,
            denoise_method=self.denoise_method,
            include_gabor=self.include_gabor,
            vessel_channel=self.vessel_channel,
        )
        timings["dsp_enhance_ms"] = (time.perf_counter() - t0) * 1000.0

        hand_mask = dsp["mask"]
        roi_mask = dsp["roi_mask"]
        tensor_3ch = dsp["tensor_3ch"]

        # ------------------------------------------------------------------
        # 4. AI Segmentation (U-Net) — falls back to OpenCV baseline if U-Net
        #    is not available or quality is REJECT
        # ------------------------------------------------------------------
        ai_mask = None
        ai_confidence = None
        baseline_mask = None
        dice_vs_baseline = None

        if self.use_ai and status != "REJECT":
            # Try U-Net first
            if self._unet_ready and self._unet is not None:
                t0 = time.perf_counter()
                ai_mask, ai_confidence = segment_vein(
                    self._unet, tensor_3ch, device="cpu"
                )
                timings["ai_unet_ms"] = (time.perf_counter() - t0) * 1000.0
            else:
                timings["ai_unet_ms"] = 0.0

            # Always compute OpenCV baseline for comparison / fallback
            t0 = time.perf_counter()
            baseline_mask = opencv_baseline_mask(
                dsp["flat_field"], dsp["enhanced"], dsp["frangi"], roi_mask
            )
            timings["ai_baseline_ms"] = (time.perf_counter() - t0) * 1000.0

            # If U-Net failed / not ready, use baseline as AI mask
            if ai_mask is None and baseline_mask is not None:
                ai_mask = baseline_mask
                ai_confidence = None
                timings["ai_unet_ms"] = timings.get("ai_baseline_ms", 0.0)

            # Dice between U-Net and baseline (if both available)
            if ai_mask is not None and baseline_mask is not None:
                dice_vs_baseline = _dice_coefficient(ai_mask, baseline_mask)

        timings["total_ms"] = sum(v for k, v in timings.items() if k != "total_ms")

        return PipelineResult(
            status=status,
            quality_score=score,
            quality_reasons=reasons,
            quality_metrics={
                k: v for k, v in quality.items()
                if k not in ("status", "score", "reasons")
            },
            hand_mask=hand_mask,
            roi_mask=roi_mask,
            tensor_3ch=tensor_3ch,
            denoised=dsp.get("denoised"),
            flat_field=dsp.get("flat_field"),
            clahe=dsp.get("enhanced"),
            frangi=dsp.get("frangi"),
            gabor=dsp.get("gabor"),
            ai_mask=ai_mask,
            ai_confidence=ai_confidence,
            baseline_mask=baseline_mask,
            dice_vs_baseline=dice_vs_baseline,
            latency_ms=timings,
        )


def _dice_coefficient(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Dice coefficient between two binary masks."""
    a = (mask_a > 127).astype(np.uint8)
    b = (mask_b > 127).astype(np.uint8)
    intersection = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def encode_image_png(image: np.ndarray) -> bytes:
    """Encode a numpy image (grayscale or BGR) to PNG bytes."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    success, buf = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Failed to encode image to PNG")
    return buf.tobytes()


def encode_mask_png(mask: np.ndarray) -> bytes:
    """Encode a binary mask to PNG bytes (0/255)."""
    if mask.dtype != np.uint8:
        mask = (mask > 127).astype(np.uint8) * 255
    return encode_image_png(mask)