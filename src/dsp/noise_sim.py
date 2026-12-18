from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def calculate_snr(clean: np.ndarray, degraded: np.ndarray) -> float:
    """Signal-to-Noise Ratio (SNR) in dB."""
    clean_f = clean.astype(np.float64)
    noise = degraded.astype(np.float64) - clean_f
    signal_power = np.sum(clean_f ** 2)
    noise_power = np.sum(noise ** 2)
    if noise_power == 0:
        return float("inf")
    if signal_power == 0:
        return 0.0
    return float(10.0 * np.log10(signal_power / noise_power))


def calculate_psnr(clean: np.ndarray, degraded: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (PSNR) in dB for uint8 images."""
    mse = np.mean((clean.astype(np.float64) - degraded.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def calculate_ssim(clean: np.ndarray, degraded: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) in [-1, 1]."""
    return float(ssim(clean, degraded, data_range=255))


def load_standard_gray(path: str | Path, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Load image as standard 256x256 grayscale uint8 (DSP-AI interface contract)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"Empty image file: {p}")
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not decode image: {p}")
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def add_gaussian_noise(img: np.ndarray, sigma: float = 20.0, seed: int = 42) -> np.ndarray:
    """Simulate additive thermal/sensor Gaussian noise."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(img: np.ndarray, amount: float = 0.03, seed: int = 42) -> np.ndarray:
    """Simulate dead/hot pixel salt-and-pepper noise."""
    rng = np.random.default_rng(seed)
    noisy = img.copy()
    mask = rng.random(img.shape)
    noisy[mask < amount / 2.0] = 0
    noisy[(mask >= amount / 2.0) & (mask < amount)] = 255
    return noisy


def add_uneven_illumination(img: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Simulate smooth illumination gradient / shadow across the hand."""
    h, w = img.shape
    x = np.linspace(-1.0, 1.0, w)
    y = np.linspace(-1.0, 1.0, h)
    xx, yy = np.meshgrid(x, y)
    ramp = 0.25 * (xx + yy) + 0.5
    light_map = np.clip(1.0 - strength * ramp, 0.15, 1.0)
    return np.clip(img.astype(np.float64) * light_map, 0, 255).astype(np.uint8)


def add_motion_blur(img: np.ndarray, kernel_size: int = 9) -> np.ndarray:
    """Simulate horizontal hand motion blur."""
    k = max(3, int(kernel_size) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def find_default_image() -> Path:
    """Pick the first valid image from data/sample_vein or data/raw_vein."""
    for folder in (Path("data/sample_vein"), Path("data/raw_vein")):
        if folder.exists():
            matches = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
            if matches:
                return matches[0]
    raise SystemExit("No images found in data/sample_vein/ or data/raw_vein/.")


def main() -> None:
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_default_image()
    print(f"Testing on: {img_path}")

    clean = load_standard_gray(img_path, size=(256, 256))
    gauss = add_gaussian_noise(clean, sigma=22.0)
    sp = add_salt_pepper_noise(clean, amount=0.03)
    light = add_uneven_illumination(clean, strength=0.65)
    blur = add_motion_blur(clean, kernel_size=9)
    combo = add_gaussian_noise(
        add_motion_blur(add_uneven_illumination(clean, strength=0.5), kernel_size=5),
        sigma=15.0,
    )

    cases = [
        ("Clean (256x256)", clean),
        ("Gaussian (s=22)", gauss),
        ("Salt & Pepper (3%)", sp),
        ("Uneven Light", light),
        ("Motion Blur (k=9)", blur),
        ("Combined Harsh", combo),
    ]

    print(f"{'Scenario':20s} | {'SNR (dB)':>9s} | {'PSNR (dB)':>9s} | {'SSIM':>6s}")
    print("-" * 55)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    for ax, (label, img) in zip(axes.flat, cases):
        snr_v = calculate_snr(clean, img)
        psnr_v = calculate_psnr(clean, img)
        ssim_v = calculate_ssim(clean, img)
        print(f"{label:20s} | {snr_v:9.2f} | {psnr_v:9.2f} | {ssim_v:6.3f}")
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        if label.startswith("Clean"):
            ax.set_title(label, fontsize=9)
        else:
            ax.set_title(f"{label}\nSNR={snr_v:.1f} dB | PSNR={psnr_v:.1f} | SSIM={ssim_v:.2f}", fontsize=8)
        ax.axis("off")

    out_path = Path("results/noise_comparison.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nComparison plot saved to: {out_path}")


if __name__ == "__main__":
    main()