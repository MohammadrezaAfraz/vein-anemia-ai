"""Smoke test for the DSP+AI pipeline (no FastAPI/Streamlit required).

Creates a synthetic NIR-like hand-vein image, runs the full pipeline, and
prints quality gate + segmentation results. Saves output visuals to results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.backend.pipeline import VeinPipeline, encode_mask_png, encode_image_png
from src.ai.metrics import evaluate_mask


def make_synthetic_hand_vein(size: int = 256) -> np.ndarray:
    """Create a synthetic grayscale hand-vein image for testing."""
    rng = np.random.default_rng(42)
    img = rng.integers(120, 180, size=(size, size), dtype=np.uint8)

    # Hand ellipse foreground
    yy, xx = np.ogrid[:size, :size]
    hand = ((xx - size / 2) ** 2 / (0.35 * size) ** 2 +
            (yy - size / 2) ** 2 / (0.45 * size) ** 2 <= 1.0)

    # Dark vein-like tubes
    vein_mask = np.zeros((size, size), dtype=np.uint8)
    for cx, cy, r in [(0.30, 0.50, 0.02), (0.45, 0.42, 0.015),
                      (0.55, 0.55, 0.02), (0.65, 0.48, 0.015)]:
        cv2.ellipse(
            vein_mask,
            (int(cx * size), int(cy * size)),
            (int(r * size), int(r * size * 0.3)),
            30, 0, 360, 255, -1
        )

    img = np.where(hand, img, 40).astype(np.uint8)  # darker background
    img = np.where(vein_mask > 0, np.clip(img - 60, 0, 255), img)  # dark veins
    return img, hand, vein_mask


def main() -> None:
    img, hand_gt, vein_gt = make_synthetic_hand_vein(256)

    print("Running VeinPipeline on synthetic image ...")
    pipeline = VeinPipeline(
        image_size=(256, 256),
        use_ai=True,
        unet_checkpoint=None,  # random weights (no training yet)
        denoise_method="median_bilateral",
        vessel_channel="frangi",
        include_gabor=False,
    )

    result = pipeline.run(img, image_name="synthetic.png")

    # Print report
    print(f"\n{'=' * 50}")
    print(f"STATUS        : {result.status}")
    print(f"QUALITY SCORE : {result.quality_score} / 100")
    print(f"REASONS       : {', '.join(result.quality_reasons)}")
    print(f"{'=' * 50}")

    if result.latency_ms:
        print("\nLatency breakdown (ms):")
        for k, v in result.latency_ms.items():
            print(f"  {k:<20s}: {v:6.1f} ms")

    # Metrics vs ground truth (synthetic)
    print("\nMetrics vs synthetic ground-truth vein mask:")
    if result.ai_mask is not None:
        m_ai = evaluate_mask(result.ai_mask, vein_gt)
        print(f"  AI (U-Net random)     : dice={m_ai['dice']:.3f} iou={m_ai['iou']:.3f} "
              f"prec={m_ai['precision']:.3f} rec={m_ai['recall']:.3f} f1={m_ai['f1']:.3f}")
    if result.baseline_mask is not None:
        m_bl = evaluate_mask(result.baseline_mask, vein_gt)
        print(f"  OpenCV baseline       : dice={m_bl['dice']:.3f} iou={m_bl['iou']:.3f} "
              f"prec={m_bl['precision']:.3f} rec={m_bl['recall']:.3f} f1={m_bl['f1']:.3f}")

    # Dice between AI and baseline
    if result.dice_vs_baseline is not None:
        print(f"\nDice (AI vs baseline): {result.dice_vs_baseline:.3f}")

    # Save visualization
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    plots = [
        ("Input", img, "gray"),
        ("Hand mask", result.hand_mask, "gray"),
        ("Flat-field", result.flat_field, "gray"),
        ("CLAHE", result.clahe, "gray"),
        ("Frangi", result.frangi, "gray"),
        ("AI mask", result.ai_mask if result.ai_mask is not None else np.zeros_like(img), "gray"),
        ("Baseline mask", result.baseline_mask if result.baseline_mask is not None else np.zeros_like(img), "gray"),
        ("GT vein", vein_gt * 255, "gray"),
    ]
    for ax, (title, arr, cmap) in zip(axes.flat, plots):
        ax.imshow(arr, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    out_png = out_dir / "pipeline_smoke_test.png"
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\nVisualization saved to: {out_png}")
    print("\nPipeline smoke test PASSED.")


if __name__ == "__main__":
    main()