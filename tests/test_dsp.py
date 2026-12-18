from pathlib import Path
import sys
import unittest
import numpy as np

DSP_DIR = Path(__file__).resolve().parents[1] / "src" / "dsp"
if str(DSP_DIR) not in sys.path:
    sys.path.insert(0, str(DSP_DIR))

from anemia_preprocess import make_synthetic_conjunctiva_demo, preprocess_conjunctiva_for_ai
from benchmark_dsp import wiener_motion_deblur
from enhance import enhance_for_ai
from export_manifest import assign_subject_splits, make_pseudo_mask
from noise_sim import add_gaussian_noise, add_motion_blur, add_salt_pepper_noise, calculate_ssim
from quality_gate import evaluate_quality


def _synthetic_hand(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xn = (xx / (size - 1)) * 2.0 - 1.0
    yn = (yy / (size - 1)) * 2.0 - 1.0
    img = np.zeros((size, size), dtype=np.float32)
    hand = (xn / 0.62) ** 2 + (yn / 0.72) ** 2 <= 1.0
    img[hand] = 175.0 - 20.0 * (xn[hand] ** 2 + yn[hand] ** 2)
    for x0 in (-0.18, 0.05, 0.22):
        vein = hand & (np.abs(xn - (x0 + 0.08 * np.sin(3.5 * yn))) < 0.028)
        img[vein] -= 42.0
    return np.clip(img, 0, 255).astype(np.uint8)


class TestVeinAndAnemiaDSP(unittest.TestCase):
    def test_enhance_contract_and_channels(self) -> None:
        hand = _synthetic_hand(256)
        res_f = enhance_for_ai(hand, vessel_channel="frangi", include_gabor=True)
        self.assertEqual(res_f["tensor_3ch"].shape, (256, 256, 3))
        self.assertEqual(res_f["tensor_3ch"].dtype, np.uint8)
        self.assertTrue(np.isfinite(res_f["tensor_3ch"]).all())
        self.assertTrue(bool(res_f["has_dark_bg"]))
        self.assertIn("gabor", res_f)
        self.assertEqual(res_f["gabor"].shape, (256, 256))

        res_g = enhance_for_ai(hand, vessel_channel="gabor", include_gabor=False)
        self.assertEqual(res_g["tensor_3ch"].shape, (256, 256, 3))

        # Tightly cropped bright ROI fallback
        bright_roi = np.full((200, 200), 150, dtype=np.uint8)
        res_roi = enhance_for_ai(bright_roi)
        self.assertFalse(bool(res_roi["has_dark_bg"]))
        self.assertEqual(res_roi["tensor_3ch"].shape, (256, 256, 3))

    def test_quality_gate_behavior(self) -> None:
        hand = _synthetic_hand(256)
        q_clean = evaluate_quality(hand)
        self.assertEqual(q_clean["status"], "PASS")

        noisy = add_gaussian_noise(hand, sigma=25.0, seed=7)
        q_noisy = evaluate_quality(noisy)
        self.assertLess(q_noisy["score"], q_clean["score"])
        self.assertIn("high_noise", q_noisy["reasons"])

        sp = add_salt_pepper_noise(hand, amount=0.04, seed=7)
        q_sp = evaluate_quality(sp)
        self.assertIn("impulse_noise", q_sp["reasons"])

        blank = np.zeros((256, 256), dtype=np.uint8)
        q_blank = evaluate_quality(blank)
        self.assertEqual(q_blank["status"], "REJECT")

    def test_wiener_improves_motion_blur_ssim(self) -> None:
        hand = _synthetic_hand(256)
        blurred = add_motion_blur(hand, kernel_size=9)
        restored = wiener_motion_deblur(blurred, kernel_size=9, reg_k=0.01, pad=16)
        self.assertEqual(restored.shape, hand.shape)
        self.assertEqual(restored.dtype, np.uint8)
        self.assertGreater(calculate_ssim(hand, restored), calculate_ssim(hand, blurred))

    def test_manifest_helpers_no_leakage(self) -> None:
        subjects = [f"s{i}" for i in range(60)]
        split_map = assign_subject_splits(subjects, seed=42)
        self.assertEqual(set(split_map.keys()), set(subjects))
        self.assertEqual(set(split_map.values()), {"train", "val", "test"})

        hand = _synthetic_hand(256)
        res = enhance_for_ai(hand)
        pmask = make_pseudo_mask(res["frangi"], res["roi_mask"])
        self.assertEqual(pmask.shape, (256, 256))
        self.assertEqual(int(np.sum((pmask > 0) & (res["roi_mask"] == 0))), 0)

    def test_conjunctiva_preprocess_contract_and_redness_preservation(self) -> None:
        _, deg_bgr, roi_mask = make_synthetic_conjunctiva_demo(size=256)
        r_none = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="none", wb_strength=0.0)
        r_sog = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="shades_of_gray", wb_strength=0.25)
        r_gw = preprocess_conjunctiva_for_ai(deg_bgr, roi_mask=roi_mask, wb_mode="gray_world", wb_strength=1.0)

        self.assertEqual(r_sog["enhanced_rgb"].shape, (256, 256, 3))
        self.assertEqual(r_sog["enhanced_rgb"].dtype, np.uint8)
        self.assertGreater(r_sog["features"]["glare_ratio"], 0.01)
        # Conservative SoG preserves erythema index much better than full Gray-World
        self.assertGreater(r_sog["features"]["erythema_index"], r_gw["features"]["erythema_index"])
        self.assertLess(r_sog["features"]["erythema_index"], r_none["features"]["erythema_index"])


if __name__ == "__main__":
    unittest.main()