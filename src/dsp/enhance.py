from pathlib import Path
import sys
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.filters import frangi

try:
    from .noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        calculate_psnr,
        calculate_snr,
        calculate_ssim,
        find_default_image,
        load_standard_gray,
    )
except ImportError:
    from noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        calculate_psnr,
        calculate_snr,
        calculate_ssim,
        find_default_image,
        load_standard_gray,
    )


def _erode_mask(mask: np.ndarray, ksize: int) -> np.ndarray:
    """Erode binary uint8 mask safely; fall back if foreground becomes too small."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(mask, k, iterations=1)
    if float(np.mean(eroded > 0)) < 0.05:
        return mask
    return eroded


def estimate_hand_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect hand foreground mask when a dark background exists.

    Returns (mask_uint8_0_255, has_dark_background).
    """
    border_px = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.percentile(border_px, 40)) > 35.0:
        return np.full(gray.shape, 255, dtype=np.uint8), False

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, raw_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    if num_labels <= 1:
        return np.full(gray.shape, 255, dtype=np.uint8), False

    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.where(labels == largest_idx, 255, 0).astype(np.uint8)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = (binary_fill_holes(mask > 0).astype(np.uint8)) * 255

    fg_ratio = float(np.mean(mask > 0))
    if fg_ratio < 0.10 or fg_ratio > 0.96:
        return np.full(gray.shape, 255, dtype=np.uint8), False

    return mask, True


def denoise_image(gray: np.ndarray, method: str = "median_bilateral") -> np.ndarray:
    """Apply edge-preserving denoising."""
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=7, sigmaColor=40, sigmaSpace=40)
    if method == "median_bilateral":
        med = cv2.medianBlur(gray, 3)
        return cv2.bilateralFilter(med, d=7, sigmaColor=40, sigmaSpace=40)
    if method == "nlm":
        med = cv2.medianBlur(gray, 3)
        return cv2.fastNlMeansDenoising(med, None, h=12, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unknown denoising method: {method}")


def flat_field_normalize(
    gray: np.ndarray,
    mask: np.ndarray,
    sigma: float = 20.0,
    target_median: float = 135.0,
) -> np.ndarray:
    """Normalized-convolution flat-field correction to remove uneven illumination."""
    m = mask > 0
    if not np.any(m):
        return gray.copy()

    img_f = gray.astype(np.float32)
    mask_f = m.astype(np.float32)
    hand_median = float(np.median(gray[m]))

    w_blur = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma)
    img_blur = cv2.GaussianBlur(img_f * mask_f, (0, 0), sigmaX=sigma)
    bg = np.where(w_blur > 1e-4, img_blur / np.maximum(w_blur, 1e-4), max(hand_median, 15.0))
    bg = np.maximum(bg, 15.0)

    corrected = np.clip((img_f / bg) * target_median, 0, 255).astype(np.uint8)
    out = np.zeros_like(gray)
    out[m] = corrected[m]
    return out


def _compute_fill_indices(seed_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    m = seed_mask > 0
    if np.all(m) or not np.any(m):
        return None
    _, indices = distance_transform_edt(~m, return_indices=True)
    return indices[0], indices[1]


def _fill_outside_mask(
    gray: np.ndarray,
    seed_mask: np.ndarray,
    fill_indices: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Extend nearest interior skin pixel outward to prevent border step/trench artifacts."""
    if fill_indices is not None:
        return gray[fill_indices[0], fill_indices[1]].copy()
    idx = _compute_fill_indices(seed_mask)
    if idx is None:
        return gray.copy()
    return gray[idx[0], idx[1]].copy()


def apply_clahe_masked(
    gray: np.ndarray,
    mask: np.ndarray,
    fill_mask: np.ndarray | None = None,
    fill_indices: tuple[np.ndarray, np.ndarray] | None = None,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE inside the hand mask without dark-border histogram distortion."""
    seed = fill_mask if fill_mask is not None else mask
    filled = _fill_outside_mask(gray, seed, fill_indices=fill_indices)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    out = clahe.apply(filled)
    out[mask == 0] = 0
    return out


def _normalize_response_u8(resp: np.ndarray, roi_mask: np.ndarray, pct: float = 99.0) -> np.ndarray:
    m = roi_mask > 0
    out = np.zeros(resp.shape, dtype=np.uint8)
    if not np.any(m):
        return out
    vals = np.maximum(resp[m], 0.0)
    scale = float(np.percentile(vals, pct))
    if scale > 1e-8:
        out[m] = np.clip((vals / scale) * 255.0, 0, 255).astype(np.uint8)
    return out


def apply_frangi_masked(
    gray: np.ndarray,
    roi_mask: np.ndarray,
    fill_mask: np.ndarray | None = None,
    fill_indices: tuple[np.ndarray, np.ndarray] | None = None,
    sigmas: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
) -> np.ndarray:
    """Highlight dark tubular vein structures using multiscale Frangi without contour bias."""
    seed = fill_mask if fill_mask is not None else roi_mask
    filled = _fill_outside_mask(gray, seed, fill_indices=fill_indices).astype(np.float32) / 255.0
    resp = frangi(filled, sigmas=sigmas, black_ridges=True, mode="reflect")
    return _normalize_response_u8(resp, roi_mask, pct=99.0)


def apply_gabor_masked(
    gray: np.ndarray,
    roi_mask: np.ndarray,
    fill_mask: np.ndarray | None = None,
    fill_indices: tuple[np.ndarray, np.ndarray] | None = None,
    n_angles: int = 8,
) -> np.ndarray:
    """Highlight dark veins using a zero-mean oriented Gabor filter bank."""
    seed = fill_mask if fill_mask is not None else roi_mask
    filled = 255.0 - _fill_outside_mask(gray, seed, fill_indices=fill_indices).astype(np.float32)
    max_resp = np.zeros_like(filled, dtype=np.float32)
    for i in range(n_angles):
        theta = i * np.pi / n_angles
        kernel = cv2.getGaborKernel(
            (15, 15), sigma=3.0, theta=theta, lambd=8.0, gamma=0.5, psi=0.0, ktype=cv2.CV_32F
        )
        kernel -= float(np.mean(kernel))
        resp = cv2.filter2D(filled, cv2.CV_32F, kernel)
        max_resp = np.maximum(max_resp, resp)
    return _normalize_response_u8(max_resp, roi_mask, pct=99.0)


def apply_unsharp_mask(
    gray: np.ndarray,
    roi_mask: np.ndarray,
    sigma: float = 1.2,
    amount: float = 0.8,
) -> np.ndarray:
    """Optional mild sharpening for pure motion-blur recovery (keep off on noisy frames)."""
    blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sigma)
    sharp = np.clip(gray.astype(np.float32) + amount * (gray.astype(np.float32) - blur), 0, 255).astype(np.uint8)
    out = np.zeros_like(gray)
    m = roi_mask > 0
    out[m] = sharp[m]
    return out


def calculate_vein_cnr(gray: np.ndarray, roi_mask: np.ndarray) -> float:
    """Reference-free dark-vein Contrast-to-Noise Ratio proxy inside ROI.

    Compares dark candidate vein quantile (<= p15) against mid-tone skin ([p30, p85]).
    Intended only for comparing grayscale stages (input, denoised, flat_field, clahe).
    """
    m = roi_mask > 0
    if not np.any(m):
        return 0.0
    vals = gray[m].astype(np.float64)
    p15, p30, p85 = np.percentile(vals, [15, 30, 85])
    vein = vals[vals <= p15]
    skin = vals[(vals >= p30) & (vals <= p85)]
    if vein.size == 0 or skin.size == 0:
        return 0.0
    return float(abs(np.mean(skin) - np.mean(vein)) / max(float(np.std(skin)), 1e-6))


def enhance_for_ai(
    gray: np.ndarray,
    size: tuple[int, int] = (256, 256),
    denoise_method: str = "median_bilateral",
    include_gabor: bool = False,
    vessel_channel: str = "frangi",
) -> dict[str, object]:
    """DSP-AI interface contract (final default: [flat_field, clahe, frangi])."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if (gray.shape[1], gray.shape[0]) != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.uint8)

    t0 = time.perf_counter()
    hand_mask, has_bg = estimate_hand_mask(gray)
    if has_bg:
        fill_mask = _erode_mask(hand_mask, 5)
        roi_mask = _erode_mask(hand_mask, 11)
        fill_indices = _compute_fill_indices(fill_mask)
    else:
        fill_mask = hand_mask
        roi_mask = hand_mask
        fill_indices = None

    denoised = denoise_image(gray, method=denoise_method)
    flat = flat_field_normalize(denoised, hand_mask, sigma=20.0, target_median=135.0)
    clahe = apply_clahe_masked(
        flat, hand_mask, fill_mask=fill_mask, fill_indices=fill_indices, clip_limit=2.0, tile_grid=(8, 8)
    )
    frangi_u8 = apply_frangi_masked(
        clahe, roi_mask, fill_mask=fill_mask, fill_indices=fill_indices, sigmas=(1.0, 2.0, 3.0, 4.0)
    )

    if vessel_channel == "gabor":
        gabor_u8 = apply_gabor_masked(
            clahe, roi_mask, fill_mask=fill_mask, fill_indices=fill_indices, n_angles=8
        )
        vessel_map = gabor_u8
    else:
        gabor_u8 = None
        vessel_map = frangi_u8

    tensor_3ch = np.stack([flat, clahe, vessel_map], axis=-1)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    result: dict[str, object] = {
        "denoised": denoised,
        "flat_field": flat,
        "enhanced": clahe,
        "frangi": frangi_u8,
        "mask": hand_mask,
        "roi_mask": roi_mask,
        "has_dark_bg": has_bg,
        "tensor_3ch": tensor_3ch,
        "latency_ms": latency_ms,
    }
    if include_gabor:
        result["gabor"] = gabor_u8 if gabor_u8 is not None else apply_gabor_masked(
            clahe, roi_mask, fill_mask=fill_mask, fill_indices=fill_indices, n_angles=8
        )
    return result


def main() -> None:
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_default_image()
    print(f"Enhancing: {img_path}")

    clean = load_standard_gray(img_path, size=(256, 256))
    clean_ff = enhance_for_ai(clean, denoise_method="median_bilateral", include_gabor=False)["flat_field"]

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
        f"{'Scenario':18s} | {'In->Dn SNR':>14s} | {'In->Dn SSIM':>14s} | "
        f"{'FF SSIM':>7s} | {'CNR In->FF->CL':>18s} | {'ms':>5s}"
    )
    print(header)
    print("-" * len(header))

    fig, axes = plt.subplots(len(scenarios), 6, figsize=(14, 13))
    col_titles = ["Input", "Denoised", "Flat-Field", "CLAHE (ROI)", "Frangi (ROI)", "Gabor (ROI)"]
    latencies = []

    for row, (label, degraded) in enumerate(scenarios):
        res = enhance_for_ai(degraded, denoise_method="median_bilateral", include_gabor=True)
        dn = res["denoised"]
        ff = res["flat_field"]
        cl = res["enhanced"]
        fr = res["frangi"]
        gb = res["gabor"]
        roi = res["roi_mask"]
        ms = float(res["latency_ms"])
        latencies.append(ms)

        in_snr, dn_snr = calculate_snr(clean, degraded), calculate_snr(clean, dn)
        in_ssim, dn_ssim = calculate_ssim(clean, degraded), calculate_ssim(clean, dn)
        ff_ssim = calculate_ssim(clean_ff, ff)
        cnr_in = calculate_vein_cnr(degraded, roi)
        cnr_ff = calculate_vein_cnr(ff, roi)
        cnr_cl = calculate_vein_cnr(cl, roi)

        print(
            f"{label:18s} | {in_snr:5.1f} -> {dn_snr:5.1f} | {in_ssim:5.3f} -> {dn_ssim:5.3f} | "
            f"{ff_ssim:7.3f} | {cnr_in:4.1f}->{cnr_ff:4.1f}->{cnr_cl:4.1f} | {ms:5.1f}"
        )

        for col, im in enumerate([degraded, dn, ff, cl, fr, gb]):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    print(f"\nAverage CPU latency (3-ch tensor, excl. Gabor): {np.mean(latencies):.1f} ms/image")
    print("Channel contract tensor_3ch: [0]=flat_field, [1]=clahe, [2]=frangi (uint8, 256x256x3)")

    out_path = Path("results/enhance_comparison.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Enhancement plot saved to: {out_path}")


if __name__ == "__main__":
    main()