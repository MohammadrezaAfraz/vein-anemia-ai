"""FastAPI backend for vein-anemia-ai.

Endpoints:
  GET  /health          - health check
  POST /process         - upload image, run DSP + AI pipeline, return JSON + images
  GET  /models          - list available models / checkpoints
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import io

from src.backend.config import (
    RESULTS_DIR, MODELS_DIR, IMAGE_SIZE,
    QUALITY_REJECT_THRESHOLD, QUALITY_WARN_THRESHOLD,
)
from src.backend.pipeline import VeinPipeline, PipelineResult, encode_image_png, encode_mask_png

app = FastAPI(
    title="Vein & Anemia AI API",
    description="DSP + AI pipeline for hand-vein segmentation and preliminary anemia screening.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global pipeline instance (lazy-initialized on first request)
# ---------------------------------------------------------------------------
_pipeline: Optional[VeinPipeline] = None


def get_pipeline() -> VeinPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VeinPipeline(
            image_size=IMAGE_SIZE,
            use_ai=True,
            unet_checkpoint=None,  # will be set if a checkpoint exists
            denoise_method="median_bilateral",
            vessel_channel="frangi",
            include_gabor=False,
        )
    return _pipeline


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "vein-anemia-ai",
        "version": "0.1.0",
    }


@app.get("/models")
def list_models():
    """List available U-Net checkpoints in models/."""
    checkpoints = []
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*")):
            if p.suffix.lower() in (".pt", ".pth", ".ckpt"):
                checkpoints.append({
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                })
    return {"checkpoints": checkpoints, "default": None}


@app.post("/process")
async def process_image(
    file: UploadFile = File(..., description="NIR hand-vein image (png/jpg/bmp)"),
    use_ai: bool = Query(True, description="Run AI segmentation (U-Net + baseline)"),
    include_gabor: bool = Query(False, description="Include Gabor channel in DSP tensor"),
    vessel_channel: str = Query("frangi", description="Vessel channel: frangi or gabor"),
    denoise_method: str = Query("median_bilateral", description="Denoising method"),
    return_images: bool = Query(True, description="Return processed images as PNG"),
):
    """Upload a NIR hand-vein image and run the full DSP + AI pipeline.

    Returns JSON with quality gate results, metrics, and optionally embedded
    PNG images (as base64 data URIs) for visualization.
    """
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")

    # Read image bytes
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    # Convert BGRA -> BGR if needed
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Run pipeline
    try:
        pipeline = get_pipeline()
        # Recreate pipeline if options changed (simple approach)
        pipeline = VeinPipeline(
            image_size=IMAGE_SIZE,
            use_ai=use_ai,
            unet_checkpoint=None,
            denoise_method=denoise_method,
            vessel_channel=vessel_channel,
            include_gabor=include_gabor,
        )
        result: PipelineResult = pipeline.run(img, image_name=file.filename)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    # Build response
    response: dict = {
        "filename": file.filename,
        "status": result.status,
        "quality_score": result.quality_score,
        "quality_reasons": result.quality_reasons,
        "quality_metrics": result.quality_metrics,
        "latency_ms": result.latency_ms,
        "ai_available": result.ai_mask is not None,
        "dice_vs_baseline": result.dice_vs_baseline,
    }

    if return_images:
        # Encode key images as base64 data URIs
        import base64

        def img_to_data_uri(arr: Optional[np.ndarray], is_mask: bool = False) -> Optional[str]:
            if arr is None:
                return None
            if is_mask:
                buf = encode_mask_png(arr)
            else:
                # Ensure 3-channel BGR for display if grayscale
                if arr.ndim == 2:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                elif arr.ndim == 3 and arr.shape[2] == 1:
                    arr = cv2.cvtColor(arr.squeeze(-1), cv2.COLOR_GRAY2BGR)
                buf = encode_image_png(arr)
            b64 = base64.b64encode(buf).decode("ascii")
            return f"data:image/png;base64,{b64}"

        response["images"] = {
            "input": img_to_data_uri(cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)),
            "hand_mask": img_to_data_uri(result.hand_mask, is_mask=True),
            "roi_mask": img_to_data_uri(result.roi_mask, is_mask=True),
            "denoised": img_to_data_uri(result.denoised),
            "flat_field": img_to_data_uri(result.flat_field),
            "clahe": img_to_data_uri(result.clahe),
            "frangi": img_to_data_uri(result.frangi),
            "gabor": img_to_data_uri(result.gabor),
            "tensor_flat": img_to_data_uri(result.tensor_3ch[:, :, 0] if result.tensor_3ch is not None else None),
            "tensor_clahe": img_to_data_uri(result.tensor_3ch[:, :, 1] if result.tensor_3ch is not None else None),
            "tensor_vessel": img_to_data_uri(result.tensor_3ch[:, :, 2] if result.tensor_3ch is not None else None),
            "ai_mask": img_to_data_uri(result.ai_mask, is_mask=True),
            "baseline_mask": img_to_data_uri(result.baseline_mask, is_mask=True),
        }

    return JSONResponse(content=response)


@app.get("/process/sample")
def process_sample():
    """Run the pipeline on the first available sample image (for demo/testing)."""
    from src.dsp.noise_sim import find_default_image
    try:
        sample_path = find_default_image()
    except SystemExit:
        raise HTTPException(status_code=404, detail="No sample images found in data/sample_vein/ or data/raw_vein/")

    import base64
    from fastapi.responses import JSONResponse

    img = cv2.imread(str(sample_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Could not read sample: {sample_path}")

    pipeline = VeinPipeline(
        image_size=IMAGE_SIZE,
        use_ai=True,
        unet_checkpoint=None,
        denoise_method="median_bilateral",
        vessel_channel="frangi",
        include_gabor=False,
    )
    result: PipelineResult = pipeline.run(img, image_name=sample_path.name)

    def img_to_data_uri(arr: Optional[np.ndarray], is_mask: bool = False) -> Optional[str]:
        if arr is None:
            return None
        if is_mask:
            buf = encode_mask_png(arr)
        else:
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 3 and arr.shape[2] == 1:
                arr = cv2.cvtColor(arr.squeeze(-1), cv2.COLOR_GRAY2BGR)
            buf = encode_image_png(arr)
        b64 = base64.b64encode(buf).decode("ascii")
        return f"data:image/png;base64,{b64}"

    return JSONResponse(content={
        "sample_path": str(sample_path),
        "status": result.status,
        "quality_score": result.quality_score,
        "quality_reasons": result.quality_reasons,
        "quality_metrics": result.quality_metrics,
        "latency_ms": result.latency_ms,
        "dice_vs_baseline": result.dice_vs_baseline,
        "images": {
            "input": img_to_data_uri(cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)),
            "hand_mask": img_to_data_uri(result.hand_mask, is_mask=True),
            "roi_mask": img_to_data_uri(result.roi_mask, is_mask=True),
            "denoised": img_to_data_uri(result.denoised),
            "flat_field": img_to_data_uri(result.flat_field),
            "clahe": img_to_data_uri(result.clahe),
            "frangi": img_to_data_uri(result.frangi),
            "gabor": img_to_data_uri(result.gabor),
            "ai_mask": img_to_data_uri(result.ai_mask, is_mask=True),
            "baseline_mask": img_to_data_uri(result.baseline_mask, is_mask=True),
        },
    })