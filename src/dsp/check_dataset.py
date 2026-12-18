from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

RAW_DIR = Path("data/raw_vein")
OUT_PATH = Path("results/dataset_preview.png")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image_safe(path: Path) -> np.ndarray | None:
    """Safe read that works with Unicode paths on Windows."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def main() -> None:
    images = sorted(p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    print(f"Total image files found: {len(images)}")

    if not images:
        raise SystemExit("No images found in data/raw_vein/. Put your extracted dataset there first.")

    valid = []
    bad = 0
    shape_counts = Counter()
    dtypes = set()
    ds_counts = Counter()

    for p in images:
        img = read_image_safe(p)
        if img is None:
            bad += 1
            print(f"[WARN] Could not read: {p}")
            continue
        shape_counts[img.shape] += 1
        dtypes.add(str(img.dtype))
        rel = p.relative_to(RAW_DIR)
        ds_counts[rel.parts[0] if rel.parts else "root"] += 1
        valid.append((rel, img))

    print(f"Readable images: {len(valid)} | Unreadable: {bad}")
    print(f"By folder: {dict(ds_counts)}")
    print("Top shapes (shape: count):", shape_counts.most_common(10))
    print(f"Data types: {sorted(dtypes)}")

    if not valid:
        raise SystemExit("No readable images found.")

    n_show = min(6, len(valid))
    indices = np.linspace(0, len(valid) - 1, n_show, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))

    for ax, idx in zip(axes.flat, indices):
        rel, img = valid[idx]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        elif img.shape[2] == 1:
            ax.imshow(img[:, :, 0], cmap="gray")
        elif img.shape[2] == 4:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGRA2RGB))
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{rel.as_posix()}\n{img.shape} | {img.dtype}", fontsize=7)
        ax.axis("off")

    for ax in axes.flat[n_show:]:
        ax.axis("off")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Preview saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()