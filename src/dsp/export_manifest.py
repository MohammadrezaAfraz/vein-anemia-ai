from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import random
import cv2
import numpy as np

try:
    from .enhance import enhance_for_ai
    from .noise_sim import load_standard_gray
    from .quality_gate import evaluate_quality
except ImportError:
    from enhance import enhance_for_ai
    from noise_sim import load_standard_gray
    from quality_gate import evaluate_quality

RAW_ROOT = Path("data/raw_vein")
DS1_ROOT = RAW_ROOT / "dataset_1" / "Hand_Dataset"
DS2_ROOT = RAW_ROOT / "dataset_2"
OUT_CSV = Path("results/vein_manifest.csv")
PROCESSED_ROOT = Path("data/processed_vein")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_subject_splits(subjects: list[str], seed: int = 42) -> dict[str, str]:
    """Subject-grouped deterministic 70/15/15 split with zero subject leakage."""
    uniq = sorted(set(subjects))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = max(1, int(round(0.70 * n))) if n > 0 else 0
    n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
    if n >= 3 and n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    out: dict[str, str] = {}
    for i, s in enumerate(uniq):
        if i < n_train:
            out[s] = "train"
        elif i < n_train + n_val:
            out[s] = "val"
        else:
            out[s] = "test"
    return out


def make_pseudo_mask(
    frangi_u8: np.ndarray,
    roi_mask: np.ndarray,
    pct: float = 88.0,
    min_thresh: int = 35,
    min_area: int = 12,
) -> np.ndarray:
    """Create a DSP pseudo-label mask from Frangi response inside ROI.

    NOTE: This is a weak DSP pseudo-mask for prototyping U-Net, NOT human ground truth.
    """
    m = roi_mask > 0
    if not np.any(m):
        return np.zeros_like(frangi_u8)
    vals = frangi_u8[m]
    thr = max(float(min_thresh), float(np.percentile(vals, pct)))
    binary = np.where((frangi_u8 >= thr) & m, 255, 0).astype(np.uint8)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free AI handoff manifest for raw NIR datasets")
    parser.add_argument("--seed", type=int, default=42, help="Split RNG seed")
    parser.add_argument(
        "--export-processed",
        action="store_true",
        help="Also export 256x256x3 tensors, ROI masks, and DSP pseudo-masks as .npz in data/processed_vein/",
    )
    args = parser.parse_args()

    records: list[dict[str, object]] = []
    ds1_sub_hashes: dict[str, str] = {}
    ds1_subjects: list[str] = []
    ds2_subjects: list[str] = []

    # 1. Index dataset_1/Hand_Dataset subdirectories first (to detect root duplicates)
    if DS1_ROOT.exists():
        ds1_files = sorted(p for p in DS1_ROOT.rglob("*.bmp") if p.is_file())
        subdir_files = [p for p in ds1_files if len(p.relative_to(DS1_ROOT).parts) > 1]
        root_files = [p for p in ds1_files if len(p.relative_to(DS1_ROOT).parts) == 1]

        for p in subdir_files:
            rel = p.relative_to(RAW_ROOT).as_posix()
            sub_id = f"ds1_{p.relative_to(DS1_ROOT).parts[0]}"
            digest = md5_file(p)
            ds1_sub_hashes.setdefault(digest, rel)
            ds1_subjects.append(sub_id)
            records.append(
                {
                    "dataset": "dataset_1",
                    "subject_id": sub_id,
                    "rel_path": rel,
                    "abs_path": p,
                    "md5": digest,
                    "is_root_orphan": False,
                    "exact_dup_of": "",
                }
            )

        for p in root_files:
            rel = p.relative_to(RAW_ROOT).as_posix()
            digest = md5_file(p)
            dup_target = ds1_sub_hashes.get(digest, "")
            records.append(
                {
                    "dataset": "dataset_1",
                    "subject_id": "ds1_ROOT",
                    "rel_path": rel,
                    "abs_path": p,
                    "md5": digest,
                    "is_root_orphan": True,
                    "exact_dup_of": dup_target,
                }
            )

    # 2. Index dataset_2
    if DS2_ROOT.exists():
        for p in sorted(p for p in DS2_ROOT.rglob("*.png") if p.is_file()):
            rel = p.relative_to(RAW_ROOT).as_posix()
            sub_id = f"ds2_{p.relative_to(DS2_ROOT).parts[0]}"
            ds2_subjects.append(sub_id)
            records.append(
                {
                    "dataset": "dataset_2",
                    "subject_id": sub_id,
                    "rel_path": rel,
                    "abs_path": p,
                    "md5": md5_file(p),
                    "is_root_orphan": False,
                    "exact_dup_of": "",
                }
            )

    if not records:
        raise SystemExit("No raw NIR images found.")

    split_map = {}
    split_map.update(assign_subject_splits(ds1_subjects, seed=args.seed))
    split_map.update(assign_subject_splits(ds2_subjects, seed=args.seed))

    rows: list[dict[str, object]] = []
    exported = 0

    for rec in records:
        p = Path(str(rec["abs_path"]))
        gray = load_standard_gray(p, size=(256, 256))
        q = evaluate_quality(gray)

        if rec["is_root_orphan"]:
            split = "exclude_dup" if rec["exact_dup_of"] else "exclude_orphan"
        else:
            split = split_map[str(rec["subject_id"])]

        npz_rel = ""
        if args.export_processed and split in {"train", "val", "test"}:
            res = enhance_for_ai(gray, vessel_channel="frangi", include_gabor=False)
            pseudo_mask = make_pseudo_mask(res["frangi"], res["roi_mask"])
            rel_stem = Path(str(rec["rel_path"])).with_suffix(".npz")
            out_npz = PROCESSED_ROOT / rel_stem
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_npz,
                tensor_3ch=res["tensor_3ch"],
                hand_mask=res["mask"],
                roi_mask=res["roi_mask"],
                pseudo_mask=pseudo_mask,
            )
            npz_rel = out_npz.as_posix()
            exported += 1

        rows.append(
            {
                "dataset": rec["dataset"],
                "subject_id": rec["subject_id"],
                "suggested_split": split,
                "rel_path": rec["rel_path"],
                "is_root_orphan": rec["is_root_orphan"],
                "exact_dup_of": rec["exact_dup_of"],
                "md5": rec["md5"],
                "quality_status": q["status"],
                "quality_score": q["score"],
                "quality_reasons": ";".join(q["reasons"]),
                "brightness": q["brightness"],
                "contrast": q["contrast"],
                "noise_sigma": q["noise_sigma"],
                "sharpness": q["sharpness"],
                "unevenness": q["unevenness"],
                "processed_npz": npz_rel,
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    root_total = sum(1 for r in rows if r["is_root_orphan"])
    root_dups = sum(1 for r in rows if r["suggested_split"] == "exclude_dup")
    root_uniq = sum(1 for r in rows if r["suggested_split"] == "exclude_orphan")
    split_counts = Counter(r["suggested_split"] for r in rows)
    q_counts = Counter((r["dataset"], r["quality_status"]) for r in rows)

    print(f"=== Manifest Export Complete: {OUT_CSV} ===")
    print(f"Total raw NIR records: {len(rows)} (Veins_Dataset excluded)")
    print(f"Hand_Dataset root files: {root_total} | Exact MD5 dups of s*: {root_dups} | Unique orphans: {root_uniq}")
    print(f"Split counts (subject-grouped, seed={args.seed}): {dict(split_counts)}")
    print(f"Quality counts: {dict(sorted(q_counts.items()))}")
    if args.export_processed:
        print(f"Exported .npz packages (DSP pseudo-masks, NOT human GT): {exported} -> {PROCESSED_ROOT}")


if __name__ == "__main__":
    main()