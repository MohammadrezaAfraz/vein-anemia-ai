"""Quick smoke test to verify all modules import correctly."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def try_import(name: str, module: str) -> bool:
    try:
        __import__(module)
        print(f"[OK] {name}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        return False


def main() -> int:
    results = []

    # Core DSP
    results.append(try_import("dsp.noise_sim", "src.dsp.noise_sim"))
    results.append(try_import("dsp.enhance", "src.dsp.enhance"))
    results.append(try_import("dsp.quality_gate", "src.dsp.quality_gate"))
    results.append(try_import("dsp.check_dataset", "src.dsp.check_dataset"))
    results.append(try_import("dsp.export_manifest", "src.dsp.export_manifest"))

    # AI
    results.append(try_import("ai.model", "src.ai.model"))
    results.append(try_import("ai.inference", "src.ai.inference"))
    results.append(try_import("ai.baseline", "src.ai.baseline"))
    results.append(try_import("ai.metrics", "src.ai.metrics"))

    # Backend
    results.append(try_import("backend.config", "src.backend.config"))
    results.append(try_import("backend.pipeline", "src.backend.pipeline"))
    results.append(try_import("backend.main", "src.backend.main"))

    # External deps
    results.append(try_import("numpy", "numpy"))
    results.append(try_import("cv2 (opencv)", "cv2"))
    results.append(try_import("torch", "torch"))
    results.append(try_import("fastapi", "fastapi"))
    results.append(try_import("uvicorn", "uvicorn"))
    results.append(try_import("streamlit", "streamlit"))
    results.append(try_import("skimage", "skimage"))
    results.append(try_import("requests", "requests"))
    results.append(try_import("PIL", "PIL"))

    ok = all(results)
    print(f"\n{'='*40}")
    print(f"Result: {'ALL OK' if ok else 'SOME FAILED'}")
    print(f"{'='*40}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())