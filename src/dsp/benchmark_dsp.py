from pathlib import Path
import json
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    from .enhance import (
        _compute_fill_indices,
        _erode_mask,
        apply_clahe_masked,
        apply_frangi_masked,
        apply_gabor_masked,
        apply_unsharp_mask,
        calculate_vein_cnr,
        denoise_image,
        estimate_hand_mask,
        flat_field_normalize,
    )
    from .noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        calculate_psnr,
        calculate_snr,
        calculate_ssim,
        load_standard_gray,
    )
except ImportError:
    from enhance import (
        _compute_fill_indices,
        _erode_mask,
        apply_clahe_masked,
        apply_frangi_masked,
        apply_gabor_masked,
        apply_unsharp_mask,
        calculate_vein_cnr,
        denoise_image,
        estimate_hand_mask,
        flat_field_normalize,
    )
    from noise_sim import (
        add_gaussian_noise,
        add_motion_blur,
        add_salt_pepper_noise,
        add_uneven_illumination,
        calculate_psnr,
        calculate_snr,
        calculate_ssim,
        load_standard_gray,
    )

DS1_ROOT = Path("data/raw_vein/dataset_1/Hand_Dataset")
DS2_ROOT = Path("data/raw_vein/dataset_2")
OUT_PNG = Path("results/dsp_benchmark.png")
OUT_JSON = Path("results/dsp_benchmark_summary.json")


def pick_even_samples(files: list[Path], max_n: int) -> list[Path]:
    if not files:
        return []
    n = min(max_n, len(files))
    idxs = np.linspace(0, len(files) - 1, n, dtype=int)
    return [files[i] for i in idxs]


def collect_sample_set(per_dataset: int = 10) -> list[tuple[str, Path]]:
    samples: list[tuple[str, Path]] = []
    if DS1_ROOT.exists():
        # Use subject subdirectories only to avoid root orphan duplicates
        ds1_files = sorted(
            p for p in DS1_ROOT.rglob("*.bmp")
            if p.is_file() and len(p.relative_to(DS1_ROOT).parts) > 1
        )
        for p in pick_even_samples(ds1_files, per_dataset):
            samples.append(("dataset_1", p))
    if DS2_ROOT.exists():
        ds2_files = sorted(p for p in DS2_ROOT.rglob("*.png") if p.is_file())
        for p in pick_even_samples(ds2_files, per_dataset):
            samples.append(("dataset_2", p))
    return samples


def wiener_motion_deblur(
    img: np.ndarray,
    kernel_size: int = 9,
    reg_k: float = 0.01,
    pad: int = 16,
) -> np.ndarray:
    """Frequency-domain Wiener deconvolution for horizontal motion blur with reflect padding."""
    h, w = img.shape
    k = max(3, int(kernel_size) | 1)
    padded = np.pad(img.astype(np.float64), pad, mode="reflect")
    ph, pw = padded.shape

    psf = np.zeros((ph, pw), dtype=np.float64)
    psf[0, :k] = 1.0 / k
    psf = np.roll(psf, -(k // 2), axis=1)

    H = np.fft.fft2(psf)
    G = np.fft.fft2(padded)
    F_hat = (np.conj(H) / (np.abs(H) ** 2 + reg_k)) * G
    restored = np.real(np.fft.ifft2(F_hat))[pad:pad + h, pad:pad + w]
    return np.clip(restored, 0, 255).astype(np.uint8)


def main() -> None:
    samples = collect_sample_set(per_dataset=10)
    if not samples:
        raise SystemExit("No raw NIR images found in Hand_Dataset or dataset_2.")

    print(f"Running multi-image DSP benchmark on {len(samples)} raw NIR images...")
    methods = ["bilateral", "median_bilateral", "nlm"]
    noise_cases = ["Gaussian (s=22)", "Salt & Pepper (3%)", "Combined Harsh"]

    # Accumulators
    denoise_stats = {
        case: {m: {"snr": [], "psnr": [], "ssim": [], "ms": []} for m in methods}
        for case in noise_cases
    }
    deblur_stats = {
        k: {"snr": [], "psnr": [], "ssim": [], "ms": []}
        for k in ("blurred_input", "unsharp_mask", "wiener_fft")
    }
    stage_cnr = {"input": [], "flat_field": [], "clahe": []}
    vessel_ms = {"frangi": [], "gabor": []}
    ff_uneven_ssim = []

    vis_clean = vis_blur = vis_unsharp = vis_wiener = None

    for idx, (ds_name, path) in enumerate(samples):
        clean = load_standard_gray(path, size=(256, 256))
        hand_mask, has_bg = estimate_hand_mask(clean)
        if has_bg:
            fill_mask = _erode_mask(hand_mask, 5)
            roi_mask = _erode_mask(hand_mask, 11)
            fill_indices = _compute_fill_indices(fill_mask)
        else:
            fill_mask = hand_mask
            roi_mask = hand_mask
            fill_indices = None

        # 1. Denoiser ablation
        degraded_map = {
            "Gaussian (s=22)": add_gaussian_noise(clean, sigma=22.0, seed=42 + idx),
            "Salt & Pepper (3%)": add_salt_pepper_noise(clean, amount=0.03, seed=42 + idx),
            "Combined Harsh": add_gaussian_noise(
                add_motion_blur(add_uneven_illumination(clean, strength=0.5), kernel_size=5),
                sigma=15.0,
                seed=42 + idx,
            ),
        }
        for case, deg in degraded_map.items():
            for m in methods:
                t0 = time.perf_counter()
                out = denoise_image(deg, method=m)
                ms = (time.perf_counter() - t0) * 1000.0
                denoise_stats[case][m]["snr"].append(calculate_snr(clean, out))
                denoise_stats[case][m]["psnr"].append(calculate_psnr(clean, out))
                denoise_stats[case][m]["ssim"].append(calculate_ssim(clean, out))
                denoise_stats[case][m]["ms"].append(ms)

        # 2. Motion blur recovery (full-frame mask for strict apples-to-apples comparison)
        blurred = add_motion_blur(clean, kernel_size=9)
        full_mask = np.full(clean.shape, 255, dtype=np.uint8)
        deblur_stats["blurred_input"]["snr"].append(calculate_snr(clean, blurred))
        deblur_stats["blurred_input"]["psnr"].append(calculate_psnr(clean, blurred))
        deblur_stats["blurred_input"]["ssim"].append(calculate_ssim(clean, blurred))
        deblur_stats["blurred_input"]["ms"].append(0.0)

        t0 = time.perf_counter()
        unsharp = apply_unsharp_mask(blurred, full_mask, sigma=1.8, amount=1.4)
        ms_u = (time.perf_counter() - t0) * 1000.0
        deblur_stats["unsharp_mask"]["snr"].append(calculate_snr(clean, unsharp))
        deblur_stats["unsharp_mask"]["psnr"].append(calculate_psnr(clean, unsharp))
        deblur_stats["unsharp_mask"]["ssim"].append(calculate_ssim(clean, unsharp))
        deblur_stats["unsharp_mask"]["ms"].append(ms_u)

        t0 = time.perf_counter()
        wiener = wiener_motion_deblur(blurred, kernel_size=9, reg_k=0.01, pad=16)
        ms_w = (time.perf_counter() - t0) * 1000.0
        deblur_stats["wiener_fft"]["snr"].append(calculate_snr(clean, wiener))
        deblur_stats["wiener_fft"]["psnr"].append(calculate_psnr(clean, wiener))
        deblur_stats["wiener_fft"]["ssim"].append(calculate_ssim(clean, wiener))
        deblur_stats["wiener_fft"]["ms"].append(ms_w)

        if vis_clean is None and ds_name == "dataset_2":
            vis_clean, vis_blur, vis_unsharp, vis_wiener = clean, blurred, unsharp, wiener

        # 3. Illumination stability, CNR progression, and vessel filter latency
        dn = denoise_image(clean, method="median_bilateral")
        ff = flat_field_normalize(dn, hand_mask, sigma=20.0, target_median=135.0)
        cl = apply_clahe_masked(
            ff, hand_mask, fill_mask=fill_mask, fill_indices=fill_indices, clip_limit=2.0, tile_grid=(8, 8)
        )
        uneven = add_uneven_illumination(clean, strength=0.65)
        ff_uneven = flat_field_normalize(denoise_image(uneven, "median_bilateral"), hand_mask, sigma=20.0, target_median=135.0)
        ff_uneven_ssim.append(calculate_ssim(ff, ff_uneven))

        stage_cnr["input"].append(calculate_vein_cnr(clean, roi_mask))
        stage_cnr["flat_field"].append(calculate_vein_cnr(ff, roi_mask))
        stage_cnr["clahe"].append(calculate_vein_cnr(cl, roi_mask))

        t0 = time.perf_counter()
        _ = apply_frangi_masked(cl, roi_mask, fill_mask=fill_mask, fill_indices=fill_indices, sigmas=(1.0, 2.0, 3.0, 4.0))
        vessel_ms["frangi"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = apply_gabor_masked(cl, roi_mask, fill_mask=fill_mask, fill_indices=fill_indices, n_angles=8)
        vessel_ms["gabor"].append((time.perf_counter() - t0) * 1000.0)

    if vis_clean is None:
        clean = load_standard_gray(samples[0][1], size=(256, 256))
        vis_clean = clean
        vis_blur = add_motion_blur(clean, kernel_size=9)
        vis_unsharp = apply_unsharp_mask(vis_blur, np.full(clean.shape, 255, dtype=np.uint8), sigma=1.8, amount=1.4)
        vis_wiener = wiener_motion_deblur(vis_blur, kernel_size=9, reg_k=0.01, pad=16)

    # Summarize results
    summary = {
        "n_images": len(samples),
        "denoise": {},
        "deblur_motion_k9": {},
        "flat_field_uneven_ssim_mean": round(float(np.mean(ff_uneven_ssim)), 4),
        "cnr_mean": {k: round(float(np.mean(v)), 3) for k, v in stage_cnr.items()},
        "vessel_latency_ms_mean": {k: round(float(np.mean(v)), 2) for k, v in vessel_ms.items()},
    }

    print("\n=== 1) Denoiser Comparison (mean over 20 images) ===")
    print(f"{'Scenario':18s} | {'Method':17s} | {'SNR(dB)':>7s} | {'PSNR(dB)':>8s} | {'SSIM':>6s} | {'ms':>6s}")
    print("-" * 76)
    for case in noise_cases:
        summary["denoise"][case] = {}
        for m in methods:
            st = denoise_stats[case][m]
            row = {
                "snr_db": round(float(np.mean(st["snr"])), 2),
                "psnr_db": round(float(np.mean(st["psnr"])), 2),
                "ssim": round(float(np.mean(st["ssim"])), 3),
                "ms": round(float(np.mean(st["ms"])), 2),
            }
            summary["denoise"][case][m] = row
            print(f"{case:18s} | {m:17s} | {row['snr_db']:7.2f} | {row['psnr_db']:8.2f} | {row['ssim']:6.3f} | {row['ms']:6.2f}")

    print("\n=== 2) Motion Blur Recovery (k=9, mean over 20 images) ===")
    print(f"{'Method':15s} | {'SNR(dB)':>7s} | {'PSNR(dB)':>8s} | {'SSIM':>6s} | {'ms':>6s}")
    print("-" * 55)
    for k, st in deblur_stats.items():
        row = {
            "snr_db": round(float(np.mean(st["snr"])), 2),
            "psnr_db": round(float(np.mean(st["psnr"])), 2),
            "ssim": round(float(np.mean(st["ssim"])), 3),
            "ms": round(float(np.mean(st["ms"])), 2),
        }
        summary["deblur_motion_k9"][k] = row
        print(f"{k:15s} | {row['snr_db']:7.2f} | {row['psnr_db']:8.2f} | {row['ssim']:6.3f} | {row['ms']:6.2f}")

    print("\n=== 3) Enhancement & Latency Summary ===")
    print(f"Flat-Field SSIM under Uneven Light (0.65): {summary['flat_field_uneven_ssim_mean']:.4f}")
    print(f"ROI Vein CNR mean (Input -> Flat-Field -> CLAHE): "
          f"{summary['cnr_mean']['input']:.2f} -> {summary['cnr_mean']['flat_field']:.2f} -> {summary['cnr_mean']['clahe']:.2f}")
    print(f"Vessel filter CPU latency (shared fill_indices): "
          f"Frangi={summary['vessel_latency_ms_mean']['frangi']:.2f} ms | Gabor={summary['vessel_latency_ms_mean']['gabor']:.2f} ms")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot summary figure
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    # Top-left: Denoiser SSIM bars
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(noise_cases))
    width = 0.24
    for i, m in enumerate(methods):
        vals = [summary["denoise"][c][m]["ssim"] for c in noise_cases]
        ax1.bar(x + (i - 1) * width, vals, width, label=m)
    ax1.set_xticks(x)
    ax1.set_xticklabels(noise_cases, fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Mean SSIM")
    ax1.set_title("Denoiser Comparison (Mean SSIM, n=20)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Top-right: CNR progression & Vessel filter latency
    ax2 = fig.add_subplot(gs[0, 2])
    cnr_labels = ["Input", "Flat-Field", "CLAHE"]
    cnr_vals = [summary["cnr_mean"]["input"], summary["cnr_mean"]["flat_field"], summary["cnr_mean"]["clahe"]]
    ax2.bar(cnr_labels, cnr_vals, color=["#6c757d", "#2a9d8f", "#1d3557"])
    ax2.set_ylabel("Mean ROI CNR")
    ax2.set_title("Vein Contrast Proxy")
    ax2.grid(axis="y", alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 3])
    lat_labels = ["Frangi", "Gabor"]
    lat_vals = [summary["vessel_latency_ms_mean"]["frangi"], summary["vessel_latency_ms_mean"]["gabor"]]
    ax3.bar(lat_labels, lat_vals, color=["#e76f51", "#457b9d"])
    ax3.set_ylabel("CPU Time (ms)")
    ax3.set_title("Filter Latency")
    ax3.grid(axis="y", alpha=0.3)

    # Bottom row: Visual Motion Blur Recovery
    vis_items = [
        ("Clean Reference", vis_clean),
        ("Motion Blur (k=9)", vis_blur),
        ("Unsharp Mask", vis_unsharp),
        ("Wiener FFT (K=0.01)", vis_wiener),
    ]
    for col, (title, im) in enumerate(vis_items):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"\nSaved: {OUT_JSON} and {OUT_PNG}")


if __name__ == "__main__":
    main()