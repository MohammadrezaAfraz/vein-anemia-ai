"""Streamlit dashboard for vein-anemia-ai.

Run with:
    streamlit run app/streamlit_app.py

This frontend calls the FastAPI backend (/process) to run the DSP + AI
pipeline and visualizes:
  - Input image
  - Quality gate status & score
  - DSP stages: denoised, flat-field, CLAHE, Frangi, Gabor
  - AI segmentation (U-Net) vs OpenCV baseline
  - Dice overlap between AI and baseline
  - Latency breakdown
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import cv2
import streamlit as st
import requests
from PIL import Image

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vein & Anemia AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def data_uri_to_numpy(data_uri: str | None) -> np.ndarray | None:
    """Convert a base64 data URI to a numpy BGR image."""
    if not data_uri:
        return None
    try:
        header, b64 = data_uri.split(",", 1)
        buf = base64.b64decode(b64)
        nparr = np.frombuffer(buf, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def numpy_to_bytes(img: np.ndarray, ext: str = ".png") -> bytes:
    """Encode numpy image to bytes."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    success, buf = cv2.imencode(ext, img)
    if not success:
        raise RuntimeError("Failed to encode image")
    return buf.tobytes()


def call_process(
    image_file: bytes,
    filename: str,
    use_ai: bool = True,
    include_gabor: bool = False,
    vessel_channel: str = "frangi",
    denoise_method: str = "median_bilateral",
) -> dict:
    """Call the FastAPI /process endpoint."""
    files = {"file": (filename, image_file, "image/png")}
    data = {
        "use_ai": str(use_ai).lower(),
        "include_gabor": str(include_gabor).lower(),
        "vessel_channel": vessel_channel,
        "denoise_method": denoise_method,
        "return_images": "true",
    }
    resp = requests.post(f"{API_URL}/process", files=files, data=data, timeout=120)
    resp.raise_for_status()
    return resp.json()


def call_sample() -> dict:
    """Call the /process/sample endpoint."""
    resp = requests.get(f"{API_URL}/process/sample", timeout=120)
    resp.raise_for_status()
    return resp.json()


def call_health() -> dict:
    resp = requests.get(f"{API_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Vein & Anemia AI")
st.sidebar.caption("DSP + AI pipeline for hand-vein segmentation")

st.sidebar.subheader("Backend")
backend_ok = False
try:
    health = call_health()
    st.sidebar.success(f"Backend online (v{health.get('version', '?')})")
    backend_ok = True
except Exception as e:
    st.sidebar.error(f"Backend unreachable: {e}")
    st.sidebar.info("Start it with: `uvicorn src.backend.main:app --reload`")

st.sidebar.subheader("Options")
use_ai = st.sidebar.checkbox("Enable AI segmentation (U-Net + baseline)", value=True)
include_gabor = st.sidebar.checkbox("Include Gabor channel", value=False)
vessel_channel = st.sidebar.selectbox("Vessel channel", ["frangi", "gabor"], index=0)
denoise_method = st.sidebar.selectbox(
    "Denoising method",
    ["median_bilateral", "bilateral", "nlm"],
    index=0,
)

st.sidebar.subheader("Actions")
if st.sidebar.button("Load sample image", disabled=not backend_ok):
    st.session_state["load_sample"] = True

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Pipeline:** Input → Quality Gate → DSP Enhance → AI Segmentation\n\n"
    "**Disclaimer:** Research & educational only. Not a medical device."
)

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("Hand Vein Segmentation — DSP + AI")

uploaded = st.file_uploader(
    "Upload a NIR hand-vein image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    disabled=not backend_ok,
)

# Handle sample load
if st.session_state.get("load_sample"):
    st.session_state["load_sample"] = False
    try:
        sample = call_sample()
        st.session_state["last_result"] = sample
        st.session_state["last_filename"] = sample.get("sample_path", "sample")
        st.rerun()
    except Exception as e:
        st.error(f"Failed to load sample: {e}")

# ---------------------------------------------------------------------------
# Process uploaded image
# ---------------------------------------------------------------------------
result = None
filename = "upload"

if uploaded is not None:
    filename = uploaded.name
    image_bytes = uploaded.read()
    try:
        result = call_process(
            image_bytes,
            filename,
            use_ai=use_ai,
            include_gabor=include_gabor,
            vessel_channel=vessel_channel,
            denoise_method=denoise_method,
        )
        st.session_state["last_result"] = result
        st.session_state["last_filename"] = filename
    except Exception as e:
        st.error(f"Processing failed: {e}")

# Use cached result if available
if result is None and "last_result" in st.session_state:
    result = st.session_state["last_result"]
    filename = st.session_state.get("last_filename", filename)

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
if result is not None:
    st.subheader(f"Result: {filename}")

    # Quality gate banner
    status = result.get("status", "UNKNOWN")
    score = result.get("quality_score", 0.0)
    reasons = result.get("quality_reasons", [])

    col_q1, col_q2, col_q3 = st.columns([2, 1, 2])
    with col_q1:
        if status == "PASS":
            st.success(f"Quality Gate: **{status}**  (score {score}/100)")
        elif status == "WARN":
            st.warning(f"Quality Gate: **{status}**  (score {score}/100)")
        else:
            st.error(f"Quality Gate: **{status}**  (score {score}/100)")
    with col_q2:
        st.metric("Score", f"{score:.1f}")
    with col_q3:
        st.caption("Reasons: " + (", ".join(reasons) if reasons else "ok"))

    # Quality metrics detail
    with st.expander("Quality metrics detail"):
        qm = result.get("quality_metrics", {})
        cols = st.columns(4)
        metric_keys = ["fg_ratio", "brightness", "contrast", "dark_clip",
                       "bright_clip", "unevenness", "noise_sigma",
                       "impulse_ratio", "sharpness"]
        for i, key in enumerate(metric_keys):
            if key in qm:
                with cols[i % 4]:
                    st.metric(key, f"{qm[key]:.3f}" if isinstance(qm[key], float) else qm[key])

    # Latency
    with st.expander("Latency breakdown (ms)"):
        lat = result.get("latency_ms", {})
        if lat:
            lat_cols = st.columns(len(lat))
            for i, (k, v) in enumerate(lat.items()):
                with lat_cols[i % len(lat_cols)]:
                    st.metric(k, f"{v:.1f} ms")

    # AI metrics
    if result.get("ai_available"):
        dvb = result.get("dice_vs_baseline")
        if dvb is not None:
            st.metric("Dice (AI vs OpenCV baseline)", f"{dvb:.3f}")

    # Image grid
    st.subheader("Visualization")
    images = result.get("images", {})

    # Define display order
    display_order = [
        ("input", "Input"),
        ("denoised", "Denoised"),
        ("flat_field", "Flat-Field"),
        ("clahe", "CLAHE"),
        ("frangi", "Frangi"),
        ("gabor", "Gabor"),
        ("tensor_flat", "Tensor: Flat"),
        ("tensor_clahe", "Tensor: CLAHE"),
        ("tensor_vessel", "Tensor: Vessel"),
        ("hand_mask", "Hand Mask"),
        ("roi_mask", "ROI Mask"),
        ("ai_mask", "AI Mask (U-Net)"),
        ("baseline_mask", "Baseline Mask (OpenCV)"),
    ]

    # Show in rows of 4
    img_uris = {k: images.get(k) for k in display_order if images.get(k)}
    if img_uris:
        items = list(img_uris.items())
        for row_start in range(0, len(items), 4):
            row_items = items[row_start:row_start + 4]
            cols = st.columns(len(row_items))
            for col, (key, label) in zip(cols, row_items):
                with col:
                    arr = data_uri_to_numpy(images[key])
                    if arr is not None:
                        st.image(arr, channels="BGR", caption=label, use_container_width=True)
                    else:
                        st.caption(label)

    # Download buttons
    st.subheader("Downloads")
    dl_cols = st.columns(4)
    for i, (key, label) in enumerate([
        ("ai_mask", "AI Mask PNG"),
        ("baseline_mask", "Baseline Mask PNG"),
        ("clahe", "CLAHE PNG"),
        ("frangi", "Frangi PNG"),
    ]):
        if i < len(dl_cols):
            with dl_cols[i % len(dl_cols)]:
                arr = data_uri_to_numpy(images.get(key)) if images.get(key) else None
                if arr is not None:
                    buf = BytesIO()
                    Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
                    st.download_button(
                        label=label,
                        data=buf.getvalue(),
                        file_name=f"{Path(filename).stem}_{key}.png",
                        mime="image/png",
                    )
else:
    st.info("Upload a NIR hand-vein image or click 'Load sample image' to begin.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Vein & Anemia AI — Research & educational project. "
    "Not a medical device. Backend: FastAPI + OpenCV + PyTorch U-Net. "
    "Frontend: Streamlit."
)