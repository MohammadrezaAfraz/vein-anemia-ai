from pathlib import Path
import argparse
import csv
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Initial RGB quality-gate thresholds (calibrate after real conjunctiva dataset arrives)
RGB_THRESHOLDS = {
    "glare_warn": 0.04,
    "glare_reject": 0.25,
    "l_low": 25.0,
    "l_high": 88.0,
    "contrast_min": 10.0,
    "sharpness_warn": 12.0,
    "valid_min": 0.50,
}


def read_bgr_safe(path: Path) -> np.ndarray:
    """Safe BGR image read compatible with Unicode Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"Empty file: {path}")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def detect_glare_mask(
    bgr: np.ndarray,
    v_thresh: int = 215,
    s_thresh: int = 60,
    spike_delta: float = 42.0,
) -> np.ndarray:
    """Detect wet specular glare highlights on moist conjunctiva tissue."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    abs_glare = (v_ch >= v_thresh) & (s_ch <= s_thresh)
    local_bg = cv2.GaussianBlur(v_ch.astype(np.float32), (0, 0), sigmaX=11.0)
    rel_spike = (v_ch.astype(np.float32) - local_bg >= spike_delta) & (v_ch >= 195) & (s_ch <= 90)

    mask = np.where(abs_glare | rel_spike, 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(mask, k, iterations=1)


def inpaint_glare(bgr: np.ndarray, glare_mask: np.ndarray, radius: int = 4) -> np.ndarray:
    """Restore specular glare pixels from surrounding tissue using Telea inpainting."""
    if not np.any(glare_mask > 0):
        return bgr.copy()
    return cv2.inpaint(bgr, glare_mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)


def white_balance(
    bgr: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "shades_of_gray",
    strength: float = 0.55,
    power: float = 6.0,
    max_gain: float = 1.35,
) -> np.ndarray:
    """Conservative white balance excluding glare pixels.

    NOTE: Aggressive full Gray-World can suppress redness on tightly cropped pink
    conjunctiva ROIs. Prefer clamped Shades-of-Gray or sclera/card reference WB when available.
    """
    if mode == "none" or strength <= 0.0:
        return bgr.copy()
    if mode not in {"gray_world", "shades_of_gray"}:
        raise ValueError(f"Unknown wb mode: {mode}")

    m = valid_mask > 0
    if int(np.sum(m)) < 100:
        m = np.ones(bgr.shape[:2], dtype=bool)

    img_f = bgr.astype(np.float64) / 255.0
    p = 1.0 if mode == "gray_world" else float(power)
    norms = np.array(
        [float(np.mean(np.power(np.maximum(img_f[:, :, c][m], 0.0), p))) ** (1.0 / p) for c in range(3)],
        dtype=np.float64,
    )
    mean_norm = float(np.mean(norms))
    if mean_norm < 1e-6:
        return bgr.copy()

    gains = np.clip(mean_norm / np.maximum(norms, 1e-6), 1.0 / max_gain, max_gain)
    gains_eff = 1.0 + float(np.clip(strength, 0.0, 1.0)) * (gains - 1.0)
    return np.clip(img_f * gains_eff.reshape(1, 1, 3) * 255.0, 0, 255).astype(np.uint8)


def normalize_luminance_lab(
    bgr: np.ndarray,
    clip_limit: float = 1.8,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply mild CLAHE strictly to CIELAB L channel so a*/b* chromaticity stays intact."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def extract_anemia_features(
    bgr: np.ndarray,
    roi_mask: np.ndarray,
    glare_mask: np.ndarray,
) -> dict[str, float]:
    """Compute tissue redness / pallor color features excluding specular glare pixels.

    NOTE: These are uncalibrated optical proxies; calibrate against lab Hb values later.
    """
    roi_bool = roi_mask > 0
    valid_bool = roi_bool & (glare_mask == 0)
    glare_ratio = float(np.mean(glare_mask[roi_bool] > 0)) if np.any(roi_bool) else 0.0

    if not np.any(valid_bool):
        valid_bool = roi_bool if np.any(roi_bool) else np.ones(bgr.shape[:2], dtype=bool)

    b_vals = bgr[:, :, 0][valid_bool].astype(np.float64)
    g_vals = bgr[:, :, 1][valid_bool].astype(np.float64)
    r_vals = bgr[:, :, 2][valid_bool].astype(np.float64)

    eps = 1.0
    rgb_sum = r_vals + g_vals + b_vals + eps
    r_norm = float(np.mean(r_vals / rgb_sum))
    rg_ratio = float(np.mean((r_vals + eps) / (g_vals + eps)))
    ei_log = float(np.mean(np.log((r_vals + eps) / (g_vals + eps))))

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_mean = float(np.mean(lab[:, :, 0][valid_bool].astype(np.float64) * (100.0 / 255.0)))
    a_mean = float(np.mean(lab[:, :, 1][valid_bool].astype(np.float64) - 128.0))
    b_mean = float(np.mean(lab[:, :, 2][valid_bool].astype(np.float64) - 128.0))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_mean = float(np.mean(hsv[:, :, 1][valid_bool].astype(np.float64) / 255.0))

    return {
        "mean_R": round(float(np.mean(r_vals)), 2),
        "mean_G": round(float(np.mean(g_vals)), 2),
        "mean_B": round(float(np.mean(b_vals)), 2),
        "r_norm": round(r_norm, 4),
        "rg_ratio": round(rg_ratio, 4),
        "erythema_index": round(ei_log, 4),
        "L_mean": round(l_mean, 2),
        "a_star_mean": round(a_mean, 2),
        "b_star_mean": round(b_mean, 2),
        "hsv_s_mean": round(s_mean, 4),
        "glare_ratio": round(glare_ratio, 4),
    }


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def evaluate_rgb_quality(
    bgr: np.ndarray,
    roi_mask: np.ndarray,
    glare_mask: np.ndarray,
) -> dict[str, object]:
    """Evaluate illumination, glare, contrast, and focus quality on an RGB conjunctiva ROI."""
    roi_bool = roi_mask > 0
    if not np.any(roi_bool):
        roi_bool = np.ones(bgr.shape[:2], dtype=bool)

    glare_ratio = float(np.mean(glare_mask[roi_bool] > 0))
    valid_bool = roi_bool & (glare_mask == 0)
    valid_ratio = float(np.mean(valid_bool[roi_bool]))

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_u8 = lab[:, :, 0]
    l_100 = l_u8.astype(np.float64) * (100.0 / 255.0)
    l_vals = l_100[valid_bool] if np.any(valid_bool) else l_100[roi_bool]

    brightness_l = float(np.median(l_vals))
    contrast_l = float(np.percentile(l_vals, 95) - np.percentile(l_vals, 5))

    smoothed = cv2.GaussianBlur(cv2.medianBlur(l_u8, 3), (5, 5), 1.0)
    lap = cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3)
    sharpness = float(np.var(lap[roi_bool]))

    penalty = 0.0
    reasons: list[str] = []
    critical = False

    if valid_ratio < RGB_THRESHOLDS["valid_min"]:
        penalty += 40.0
        reasons.append("insufficient_valid_tissue")
        critical = True

    if glare_ratio > RGB_THRESHOLDS["glare_reject"]:
        penalty += 50.0
        reasons.append("severe_glare")
        critical = True
    elif glare_ratio > RGB_THRESHOLDS["glare_warn"]:
        penalty += 30.0 * _clamp((glare_ratio - RGB_THRESHOLDS["glare_warn"]) / 0.16)
        reasons.append("glare_present")

    if brightness_l < RGB_THRESHOLDS["l_low"]:
        penalty += 35.0 * _clamp((RGB_THRESHOLDS["l_low"] - brightness_l) / 20.0)
        reasons.append("underexposed")
    elif brightness_l > RGB_THRESHOLDS["l_high"]:
        penalty += 35.0 * _clamp((brightness_l - RGB_THRESHOLDS["l_high"]) / 12.0)
        reasons.append("overexposed")

    if contrast_l < RGB_THRESHOLDS["contrast_min"]:
        penalty += 25.0 * _clamp((RGB_THRESHOLDS["contrast_min"] - contrast_l) / 10.0)
        reasons.append("low_contrast")

    if sharpness < RGB_THRESHOLDS["sharpness_warn"]:
        penalty += 35.0 * _clamp((RGB_THRESHOLDS["sharpness_warn"] - sharpness) / RGB_THRESHOLDS["sharpness_warn"])
        reasons.append("blurry")

    score = float(np.clip(100.0 - penalty, 0.0, 100.0))
    if critical or score < 40.0:
        status = "REJECT"
    elif score < 70.0:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "score": round(score, 1),
        "reasons": reasons if reasons else ["ok"],
        "brightness_L": round(brightness_l, 1),
        "contrast_L": round(contrast_l, 1),
        "glare_ratio": round(glare_ratio, 4),
        "sharpness": round(sharpness, 2),
        "valid_ratio": round(valid_ratio, 3),
    }


def preprocess_conjunctiva_for_ai(
    bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
    size: tuple[int, int] = (256, 256),
    wb_mode: str = "shades_of_gray",
    wb_strength: float = 0.55,
    apply_clahe: bool = True,
) -> dict[str, object]:
    """DSP-AI interface contract for Phase 2 (palpebral conjunctiva anemia screening).

    Input:  BGR uint8 image (OpenCV convention), optional binary ROI mask.
    Output: dict with enhanced_rgb (256x256x3 uint8), stage images, masks,
            color proxy features, quality gate result, and CPU latency in ms.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {bgr.shape}")

    if (bgr.shape[1], bgr.shape[0]) != size:
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    bgr = bgr.astype(np.uint8)

    if roi_mask is None:
        roi_mask = np.full(bgr.shape[:2], 255, dtype=np.uint8)
    else:
        if (roi_mask.shape[1], roi_mask.shape[0]) != size:
            roi_mask = cv2.resize(roi_mask, size, interpolation=cv2.INTER_NEAREST)
        roi_mask = np.where(roi_mask > 0, 255, 0).astype(np.uint8)

    t0 = time.perf_counter()
    glare_mask = detect_glare_mask(bgr)
    valid_mask = np.where((roi_mask > 0) & (glare_mask == 0), 255, 0).astype(np.uint8)
    quality = evaluate_rgb_quality(bgr, roi_mask, glare_mask)

    deglared_bgr = inpaint_glare(bgr, glare_mask, radius=4)
    wb_bgr = white_balance(deglared_bgr, valid_mask, mode=wb_mode, strength=wb_strength)
    enhanced_bgr = normalize_luminance_lab(wb_bgr) if apply_clahe else wb_bgr.copy()
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    features = extract_anemia_features(wb_bgr, roi_mask, glare_mask)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "deglared_bgr": deglared_bgr,
        "wb_bgr": wb_bgr,
        "enhanced_bgr": enhanced_bgr,
        "enhanced_rgb": enhanced_rgb,
        "glare_mask": glare_mask,
        "valid_mask": valid_mask,
        "features": features,
        "quality": quality,
        "latency_ms": round(latency_ms, 2),
    }


def make_synthetic_conjunctiva_demo(size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic palpebral-conjunctiva test pair (clean_bgr, degraded_bgr, roi_mask)."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xn = (xx / (size - 1)) * 2.0 - 1.0
    yn = (yy / (size - 1)) * 2.0 - 1.0

    # Surrounding eyelid skin base (BGR)
    clean = np.empty((size, size, 3), dtype=np.float32)
    clean[:, :, 0] = 135.0
    clean[:, :, 1] = 158.0
    clean[:, :, 2] = 195.0

    # Inner conjunctiva elliptical strip
    dist = (xn / 0.86) ** 2 + ((yn - 0.04) / 0.46) ** 2
    roi_bool = dist <= 1.0
    soft_alpha = np.clip((1.05 - dist) / 0.12, 0.0, 1.0)[:, :, None]
    tissue_bgr = np.array([108.0, 102.0, 212.0], dtype=np.float32)
    clean = clean * (1.0 - soft_alpha) + tissue_bgr * soft_alpha

    # Subtle capillary lines inside conjunctiva
    cap_layer = np.zeros((size, size), dtype=np.float32)
    for y0, amp, freq, phase in [(-0.08, 0.04, 4.5, 0.3), (0.08, 0.05, 3.8, 1.2), (0.20, 0.03, 5.2, 2.0)]:
        xs = np.linspace(26, size - 26, 60)
        ys = size * (0.52 + 0.5 * (y0 + amp * np.sin(freq * (xs / size) * np.pi + phase)))
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(cap_layer, [pts], isClosed=False, color=1.0, thickness=1, lineType=cv2.LINE_AA)
    cap_layer = cv2.GaussianBlur(cap_layer, (3, 3), 0.7)[:, :, None]
    clean = clean * (1.0 - 0.25 * cap_layer * soft_alpha)

    clean_u8 = np.clip(clean, 0, 255).astype(np.uint8)
    roi_mask = np.where(roi_bool, 255, 0).astype(np.uint8)

    # Degrade: warm yellow cast + shadow gradient + light noise + wet specular glare
    warm_gain = np.array([0.74, 1.04, 1.12], dtype=np.float32).reshape(1, 1, 3)
    shadow = np.clip(0.76 + 0.26 * (1.0 - 0.55 * (xn + yn)), 0.50, 1.0)[:, :, None]
    degraded = clean * warm_gain * shadow + rng.normal(0.0, 3.5, clean.shape)

    glare = np.zeros((size, size), dtype=np.float32)
    for cx, cy, rx, ry in [(96, 132, 11, 5), (158, 124, 9, 4), (128, 152, 7, 3)]:
        blob = np.zeros((size, size), dtype=np.float32)
        cv2.ellipse(blob, (cx, cy), (rx, ry), -10, 0, 360, 1.0, -1)
        glare = np.maximum(glare, cv2.GaussianBlur(blob, (7, 7), 2.0))
    glare_a = np.clip(glare * 1.25, 0.0, 1.0)[:, :, None]
    spec_white = np.array([250.0, 252.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    degraded = degraded * (1.0 - glare_a) + spec_white * glare_a

    degraded_u8 = np.clip(degraded, 0, 255).astype(np.uint8)
    return clean_u8, degraded_u8, roi_mask


def run_demo(out_png: Path) -> None:
    clean_bgr, deg_bgr, roi_mask = make_synthetic_conjunctiva_demo(size=256)
    zero_glare = np.zeros(roi_mask.shape, dtype=np.uint8)
    ref_feat = extract_anemia_features(clean_bgr, roi_mask, zero_glare)

    res_none = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="none", wb_strength=0.0)
    res_sog = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="shades_of_gray", wb_strength=0.55)
    res_gw = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="gray_world", wb_strength=1.0)
    raw_deg_feat = extract_anemia_features(deg_bgr, roi_mask, zero_glare)

    print("=== Conjunctiva Anemia Preprocessing Demo (Synthetic Test Pair) ===")
    print(f"Quality Gate (degraded input): {res_sog['quality']}")
    print(f"\n{'Stage':24s} | {'EI(logR/G)':>10s} | {'a*':>6s} | {'b*':>6s} | {'r_norm':>7s} | {'Glare%':>6s} | {'ms':>5s}")
    print("-" * 82)
    rows = [
        ("Clean Ref (no glare)", ref_feat, 0.0),
        ("Degraded Raw (w/ glare)", raw_deg_feat, 0.0),
        ("No WB (Deglare+CLAHE)", res_none["features"], res_none["latency_ms"]),
        ("SoG WB 0.55 (Default)", res_sog["features"], res_sog["latency_ms"]),
        ("Full Gray-World 1.0", res_gw["features"], res_gw["latency_ms"]),
    ]
    for label, f, ms in rows:
        print(
            f"{label:24s} | {f['erythema_index']:10.4f} | {f['a_star_mean']:6.2f} | "
            f"{f['b_star_mean']:6.2f} | {f['r_norm']:7.4f} | {f['glare_ratio']*100:6.2f} | {ms:5.1f}"
        )

    print("\nNote: Full Gray-World suppresses tissue redness (EI / a*); SoG(0.55) preserves it better.")

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    panels = [
        ("Clean Reference (Synthetic)", cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)),
        ("Degraded (Cast + Shadow + Glare)", cv2.cvtColor(deg_bgr, cv2.COLOR_BGR2RGB)),
        (f"Glare Mask ({res_sog['features']['glare_ratio']*100:.1f}% ROI)", res_sog["glare_mask"]),
        ("No WB (Deglared + LAB CLAHE)", res_none["enhanced_rgb"]),
        ("Default: SoG(0.55) + LAB CLAHE", res_sog["enhanced_rgb"]),
        ("Full Gray-World(1.0) + CLAHE", res_gw["enhanced_rgb"]),
    ]
    for ax, (title, im) in zip(axes.flat, panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved demo plot: {out_png}")


def run_single_image(path: Path, out_png: Path, wb_mode: str, wb_strength: float) -> None:
    bgr = read_bgr_safe(path)
    res = preprocess_conjunctiva_for_ai(bgr, wb_mode=wb_mode, wb_strength=wb_strength)
    print(f"=== Processed: {path} ({res['latency_ms']} ms) ===")
    print("Quality:", res["quality"])
    print("Features:", res["features"])

    orig_rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    panels = [
        ("Input RGB", orig_rgb),
        (f"Glare Mask ({res['features']['glare_ratio']*100:.1f}%)", res["glare_mask"]),
        ("Deglared + WB", cv2.cvtColor(res["wb_bgr"], cv2.COLOR_BGR2RGB)),
        ("Enhanced (LAB L-CLAHE)", res["enhanced_rgb"]),
    ]
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved plot: {out_png}")


def run_batch_folder(folder: Path, out_csv: Path, wb_mode: str, wb_strength: float) -> None:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {folder}")

    rows: list[dict[str, object]] = []
    skipped = 0
    for p in files:
        try:
            bgr = read_bgr_safe(p)
            res = preprocess_conjunctiva_for_ai(bgr, wb_mode=wb_mode, wb_strength=wb_strength)
        except Exception as exc:
            skipped += 1
            print(f"[WARN] Skipped {p}: {exc}")
            continue
        q = res["quality"]
        f = res["features"]
        row: dict[str, object] = {
            "rel_path": p.relative_to(folder).as_posix(),
            "quality_status": q["status"],
            "quality_score": q["score"],
            "quality_reasons": ";".join(q["reasons"]),
            "latency_ms": res["latency_ms"],
        }
        row.update(f)
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Batch complete: {len(rows)} images saved to {out_csv} (skipped={skipped})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Palpebral conjunctiva optical/color DSP preprocessing")
    parser.add_argument("image", nargs="?", help="Optional real RGB conjunctiva image path")
    parser.add_argument("--folder", type=Path, help="Batch extract features CSV for all images in a folder")
    parser.add_argument("--wb-mode", default="shades_of_gray", choices=["none", "gray_world", "shades_of_gray"])
    parser.add_argument("--wb-strength", type=float, default=0.55)
    parser.add_argument("--out", type=Path, default=Path("results/anemia_preprocess_demo.png"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/anemia_features.csv"))
    args = parser.parse_args()

    if args.folder is not None:
        run_batch_folder(args.folder, args.out_csv, args.wb_mode, args.wb_strength)
    elif args.image:
        run_single_image(Path(args.image), args.out, args.wb_mode, args.wb_strength)
    else:
        run_demo(args.out)


if __name__ == "__main__":
    main()