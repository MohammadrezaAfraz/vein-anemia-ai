from pathlib import Path
import argparse
import csv
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    from .enhance import estimate_hand_mask
    from .noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        load_standard_gray,
    )
except ImportError:
    from enhance import estimate_hand_mask
    from noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        load_standard_gray,
    )

IMMERKAER_KERNEL = np.array(
    [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
    dtype=np.float32,
)

# Initial thresholds (to be calibrated using --scan percentiles on raw NIR datasets)
THRESHOLDS = {
    "fg_min": 0.12,
    "brightness_low": 55.0,
    "brightness_high": 225.0,
    "clip_warn": 0.08,
    "contrast_min": 30.0,
    "uneven_warn": 0.45,
    "noise_warn": 6.0,
    "impulse_warn": 0.005,
    "sharpness_warn": 10.0,
}


def _erode_mask(mask: np.ndarray, ksize: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(mask, k, iterations=1)
    return eroded if float(np.mean(eroded > 0)) >= 0.05 else mask


def _estimate_noise_sigma(gray: np.ndarray, roi_bool: np.ndarray) -> float:
    """Fast robust Gaussian noise std estimate via Immerkaer kernel + MAD."""
    resp = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, IMMERKAER_KERNEL)
    vals = np.abs(resp[roi_bool])
    if vals.size == 0:
        return 0.0
    # sum(M^2) = 36 -> std = 6 * sigma; MAD -> std via 1.4826 for Gaussian noise
    return float((1.4826 * np.median(vals)) / 6.0)


def _estimate_impulse_ratio(gray: np.ndarray, roi_bool: np.ndarray) -> float:
    """Estimate fraction of salt-and-pepper / dead-hot outlier pixels."""
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    return float(np.mean(diff[roi_bool] > 80)) if np.any(roi_bool) else 0.0


def _estimate_sharpness(gray: np.ndarray, roi_bool: np.ndarray) -> float:
    """Noise-tolerant sharpness via Laplacian variance after mild smoothing."""
    cleaned = cv2.GaussianBlur(cv2.medianBlur(gray, 3), (5, 5), 1.0)
    lap = cv2.Laplacian(cleaned, cv2.CV_32F, ksize=3)
    return float(np.var(lap[roi_bool])) if np.any(roi_bool) else 0.0


def _estimate_unevenness(gray: np.ndarray, hand_bool: np.ndarray) -> float:
    """Relative spread of smooth illumination field inside the hand mask."""
    if not np.any(hand_bool):
        return 0.0
    img_f = gray.astype(np.float32)
    mask_f = hand_bool.astype(np.float32)
    w_blur = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=20.0)
    img_blur = cv2.GaussianBlur(img_f * mask_f, (0, 0), sigmaX=20.0)
    hand_med = float(np.median(gray[hand_bool]))
    bg = np.where(w_blur > 1e-4, img_blur / np.maximum(w_blur, 1e-4), max(hand_med, 1.0))
    vals = bg[hand_bool]
    p10, p50, p90 = np.percentile(vals, [10, 50, 90])
    return float((p90 - p10) / max(p50, 1.0))


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def evaluate_quality(
    gray: np.ndarray,
    size: tuple[int, int] = (256, 256),
) -> dict[str, object]:
    """Evaluate NIR hand-vein image quality inside detected hand/ROI masks."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if (gray.shape[1], gray.shape[0]) != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.uint8)

    t0 = time.perf_counter()
    hand_mask, has_bg = estimate_hand_mask(gray)
    roi_mask = _erode_mask(hand_mask, 9) if has_bg else hand_mask
    hand_bool = hand_mask > 0
    roi_bool = roi_mask > 0

    fg_ratio = float(np.mean(hand_bool))
    brightness = float(np.median(gray[hand_bool])) if np.any(hand_bool) else 0.0
    dark_clip = float(np.mean(gray[roi_bool] <= 10)) if np.any(roi_bool) else 1.0
    bright_clip = float(np.mean(gray[roi_bool] >= 245)) if np.any(roi_bool) else 0.0
    contrast = (
        float(np.percentile(gray[roi_bool], 95) - np.percentile(gray[roi_bool], 5))
        if np.any(roi_bool)
        else 0.0
    )
    noise_sigma = _estimate_noise_sigma(gray, roi_bool)
    impulse_ratio = _estimate_impulse_ratio(gray, roi_bool)
    sharpness = _estimate_sharpness(gray, roi_bool)
    unevenness = _estimate_unevenness(gray, hand_bool)

    penalty = 0.0
    reasons: list[str] = []
    critical = False

    if fg_ratio < THRESHOLDS["fg_min"]:
        penalty += 45.0 * _clamp((THRESHOLDS["fg_min"] - fg_ratio) / THRESHOLDS["fg_min"]) + 15.0
        reasons.append("low_hand_area")
        critical = True

    if brightness < THRESHOLDS["brightness_low"]:
        penalty += 35.0 * _clamp((THRESHOLDS["brightness_low"] - brightness) / 45.0)
        reasons.append("underexposed")
    elif brightness > THRESHOLDS["brightness_high"]:
        penalty += 35.0 * _clamp((brightness - THRESHOLDS["brightness_high"]) / 30.0)
        reasons.append("overexposed")

    if dark_clip > THRESHOLDS["clip_warn"]:
        penalty += 25.0 * _clamp((dark_clip - THRESHOLDS["clip_warn"]) / 0.30)
        reasons.append("dark_clipping")
    if bright_clip > THRESHOLDS["clip_warn"]:
        penalty += 25.0 * _clamp((bright_clip - THRESHOLDS["clip_warn"]) / 0.30)
        reasons.append("bright_clipping")

    if contrast < THRESHOLDS["contrast_min"]:
        penalty += 30.0 * _clamp((THRESHOLDS["contrast_min"] - contrast) / 25.0)
        reasons.append("low_contrast")

    if unevenness > THRESHOLDS["uneven_warn"]:
        penalty += 28.0 * _clamp((unevenness - THRESHOLDS["uneven_warn"]) / 0.65)
        reasons.append("uneven_light")

    if noise_sigma > THRESHOLDS["noise_warn"]:
        penalty += 45.0 * _clamp((noise_sigma - THRESHOLDS["noise_warn"]) / 16.0)
        reasons.append("high_noise")

    if impulse_ratio > THRESHOLDS["impulse_warn"]:
        penalty += 40.0 * _clamp((impulse_ratio - THRESHOLDS["impulse_warn"]) / 0.03)
        reasons.append("impulse_noise")

    if sharpness < THRESHOLDS["sharpness_warn"]:
        penalty += 40.0 * _clamp((THRESHOLDS["sharpness_warn"] - sharpness) / THRESHOLDS["sharpness_warn"])
        reasons.append("blurry")

    score = float(np.clip(100.0 - penalty, 0.0, 100.0))
    if critical or score < 40.0:
        status = "REJECT"
    elif score < 70.0:
        status = "WARN"
    else:
        status = "PASS"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": status,
        "score": round(score, 1),
        "reasons": reasons if reasons else ["ok"],
        "fg_ratio": round(fg_ratio, 3),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "dark_clip": round(dark_clip, 3),
        "bright_clip": round(bright_clip, 3),
        "unevenness": round(unevenness, 3),
        "noise_sigma": round(noise_sigma, 2),
        "impulse_ratio": round(impulse_ratio, 4),
        "sharpness": round(sharpness, 2),
        "latency_ms": round(latency_ms, 2),
    }


def run_scenario_test(img_path: Path) -> None:
    print(f"\n=== Quality Gate Scenarios: {img_path} ===")
    clean = load_standard_gray(img_path, size=(256, 256))
    scenarios = [
        ("Clean (256x256)", clean),
        ("Gaussian (s=22)", add_gaussian_noise(clean, sigma=22.0)),
        ("Salt & Pepper (3%)", add_salt_pepper_noise(clean, amount=0.03)),
        ("Uneven Light", add_uneven_illumination(clean, strength=0.65)),
        ("Motion Blur (k=9)", add_motion_blur(clean, kernel_size=9)),
        (
            "Combined Harsh",
            add_gaussian_noise(
                add_motion_blur(add_uneven_illumination(clean, strength=0.5), kernel_size=5),
                sigma=15.0,
            ),
        ),
    ]

    header = (
        f"{'Scenario':18s} | {'Status':6s} | {'Score':5s} | {'Noise':5s} | "
        f"{'Imp%':5s} | {'Sharp':6s} | {'Unev':5s} | {'Bri':5s} | {'Con':5s} | {'ms':>4s} | Reasons"
    )
    print(header)
    print("-" * len(header))
    for label, im in scenarios:
        q = evaluate_quality(im)
        print(
            f"{label:18s} | {q['status']:6s} | {q['score']:5.1f} | {q['noise_sigma']:5.2f} | "
            f"{q['impulse_ratio']*100:5.2f} | {q['sharpness']:6.2f} | {q['unevenness']:5.3f} | "
            f"{q['brightness']:5.1f} | {q['contrast']:5.1f} | {q['latency_ms']:4.1f} | {','.join(q['reasons'])}"
        )


def collect_raw_nir_images() -> list[tuple[str, Path]]:
    """Collect raw NIR images only (explicitly excludes dataset_1/Veins_Dataset)."""
    items: list[tuple[str, Path]] = []
    ds1 = Path("data/raw_vein/dataset_1/Hand_Dataset")
    ds2 = Path("data/raw_vein/dataset_2")
    if ds1.exists():
        for p in sorted(ds1.rglob("*.bmp")):
            if p.is_file():
                items.append(("dataset_1", p))
    if ds2.exists():
        for p in sorted(ds2.rglob("*.png")):
            if p.is_file():
                items.append(("dataset_2", p))
    return items


def run_dataset_scan() -> None:
    items = collect_raw_nir_images()
    if not items:
        raise SystemExit("No raw NIR images found in Hand_Dataset or dataset_2.")

    print(f"\n=== Batch Quality Audit ({len(items)} raw NIR images; Veins_Dataset excluded) ===")
    rows: list[dict[str, object]] = []
    bad = 0

    for ds_name, p in items:
        try:
            gray = load_standard_gray(p, size=(256, 256))
        except Exception as exc:
            bad += 1
            print(f"[WARN] Skipped {p}: {exc}")
            continue
        q = evaluate_quality(gray)
        rows.append(
            {
                "dataset": ds_name,
                "path": p.as_posix(),
                "status": q["status"],
                "score": q["score"],
                "reasons": ";".join(q["reasons"]),
                "fg_ratio": q["fg_ratio"],
                "brightness": q["brightness"],
                "contrast": q["contrast"],
                "dark_clip": q["dark_clip"],
                "bright_clip": q["bright_clip"],
                "unevenness": q["unevenness"],
                "noise_sigma": q["noise_sigma"],
                "impulse_ratio": q["impulse_ratio"],
                "sharpness": q["sharpness"],
                "latency_ms": q["latency_ms"],
            }
        )

    out_csv = Path("results/quality_report.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    for ds_name in ("dataset_1", "dataset_2"):
        sub = [r for r in rows if r["dataset"] == ds_name]
        if not sub:
            continue
        statuses = {s: sum(1 for r in sub if r["status"] == s) for s in ("PASS", "WARN", "REJECT")}
        avg_ms = float(np.mean([float(r["latency_ms"]) for r in sub]))
        print(f"\n[{ds_name}] count={len(sub)} | {statuses} | avg={avg_ms:.2f} ms/img")
        for key in ("score", "brightness", "contrast", "unevenness", "noise_sigma", "sharpness", "impulse_ratio"):
            vals = np.array([float(r[key]) for r in sub], dtype=np.float64)
            p5, p50, p95 = np.percentile(vals, [5, 50, 95])
            print(f"  {key:14s}: p5={p5:7.3f} | p50={p50:7.3f} | p95={p95:7.3f}")

    # Plot 6 lowest-scoring real images for visual threshold calibration
    worst = sorted(rows, key=lambda r: float(r["score"]))[:6]
    if worst:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
        for ax, r in zip(axes.flat, worst):
            im = load_standard_gray(Path(str(r["path"])), size=(256, 256))
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            short = Path(str(r["path"])).name
            ax.set_title(
                f"{r['dataset']} / {short}\n{r['status']} ({r['score']}) | {r['reasons']}",
                fontsize=7.5,
            )
            ax.axis("off")
        for ax in axes.flat[len(worst):]:
            ax.axis("off")
        out_png = Path("results/quality_audit.png")
        plt.tight_layout()
        plt.savefig(out_png, dpi=140)
        plt.close(fig)
        print(f"\nSaved audit grid: {out_png}")

    print(f"Saved CSV report: {out_csv} (skipped={bad})")


def main() -> None:
    parser = argparse.ArgumentParser(description="NIR hand-vein DSP quality gate")
    parser.add_argument("images", nargs="*", help="Optional image paths for scenario test")
    parser.add_argument("--scan", action="store_true", help="Audit all raw NIR images and export CSV")
    args = parser.parse_args()

    if args.scan:
        run_dataset_scan()
        return

    paths = [Path(p) for p in args.images] if args.images else [
        Path("data/raw_vein/dataset_1/Hand_Dataset/1.bmp"),
        Path("data/raw_vein/dataset_2/P001/Left/P001_Left_L1.png"),
    ]
    for p in paths:
        if p.exists():
            run_scenario_test(p)
        else:
            print(f"[WARN] File not found: {p}")


if __name__ == "__main__":
    main()