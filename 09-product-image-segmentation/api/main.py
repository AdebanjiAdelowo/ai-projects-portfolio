"""FastAPI application for product image background removal.

Run locally:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Example curl:
    curl -X POST http://localhost:8000/segment \
         -F "file=@product.jpg" \
         -F "model=birefnet" \
         --output result.png

Swagger docs: http://localhost:8000/docs

Environment variables:
    SEGMENTATION_OUTPUT_DIR       where masks/composites are written
                                  (default: <project>/outputs)
    SEGMENTATION_MAX_CONCURRENCY  simultaneous inferences (default: 1)
"""

from __future__ import annotations

import io
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.inference.pipeline import PipelineResult, SegmentationPipeline
from src.models.birefnet import BiRefNetModel
from src.models.u2net import U2NetModel

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Product Image Segmentation API",
    description="Remove backgrounds from product images using BiRefNet or U2Net.",
    version="0.1.0",
)

# Anchored to the project, not the working directory, so importing the app
# from another directory does not scatter output folders.
OUTPUTS = Path(os.environ.get(
    "SEGMENTATION_OUTPUT_DIR", Path(__file__).resolve().parents[1] / "outputs"))
OUTPUTS.mkdir(parents=True, exist_ok=True)
(OUTPUTS / "composites").mkdir(exist_ok=True)
(OUTPUTS / "masks").mkdir(exist_ok=True)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS)), name="outputs")

ALLOWED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# A 10 MB PNG can decode to hundreds of megapixels; refuse before decoding.
MAX_IMAGE_PIXELS = 40_000_000

# ---------------------------------------------------------------------------
# Model cache — lazy-loaded on first request, cached per model name
# ---------------------------------------------------------------------------

_pipelines: dict[str, SegmentationPipeline] = {}
_pipeline_lock = threading.Lock()  # one thread constructs and loads a model at a time
_inference_slots = threading.BoundedSemaphore(
    max(1, int(os.environ.get("SEGMENTATION_MAX_CONCURRENCY", "1"))))


def get_pipeline(model_name: str) -> SegmentationPipeline:
    """Return a loaded pipeline, caching it only once loading succeeds."""
    with _pipeline_lock:
        if model_name not in _pipelines:
            if model_name == "birefnet":
                model = BiRefNetModel(device="cpu")
            elif model_name == "u2net":
                model = U2NetModel(device="cpu")
            else:
                raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
            pipeline = SegmentationPipeline(model, output_dir=str(OUTPUTS))
            pipeline.load()
            _pipelines[model_name] = pipeline
        return _pipelines[model_name]


async def _read_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB upload limit.")
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            width, height = pil_img.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image has too many pixels.")
            return np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except HTTPException:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image.") from exc


def _segment(image: np.ndarray, model: str, threshold: float, refine: bool,
             stem: str) -> PipelineResult:
    """Blocking model work; runs in a worker thread, never on the event loop."""
    pipeline = get_pipeline(model)
    with _inference_slots:
        return pipeline.run(image, save_outputs=True, stem=stem,
                            mask_threshold=threshold, refine=refine)


async def _run(image: np.ndarray, model: str, threshold: float, refine: bool):
    stem = "upload_" + uuid.uuid4().hex
    t0 = time.perf_counter()
    try:
        result = await run_in_threadpool(_segment, image, model, threshold, refine, stem)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000
    tag = result.model_name.lower()
    return result, elapsed_ms, stem, f"composites/{stem}_{tag}.png", f"masks/{stem}_{tag}_mask.png"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "loaded_models": list(_pipelines.keys())}


@app.post("/segment")
async def segment(
    file: UploadFile = File(..., description="Product image (JPEG or PNG)"),
    model: str = Form(default="birefnet", description="Model: birefnet | u2net"),
    threshold: float = Form(default=0.5, ge=0.0, le=1.0),
    refine: bool = Form(default=True),
    return_mask: bool = Form(default=False),
):
    """Remove background from a product image and return a transparent PNG.

    Returns the RGBA composite directly as a PNG file download.
    Set `return_mask=true` to also get the mask's URL in the `X-Mask-Url` header.
    """
    image = await _read_image(file)
    result, elapsed_ms, stem, rgba_rel, mask_rel = await _run(image, model, threshold, refine)

    headers = {
        "X-Model": model,
        "X-Processing-Ms": f"{elapsed_ms:.1f}",
        "X-Image-Width": str(result.image.shape[1]),
        "X-Image-Height": str(result.image.shape[0]),
    }
    if return_mask:
        headers["X-Mask-Url"] = f"/outputs/{mask_rel}"
    return FileResponse(
        path=str(OUTPUTS / rgba_rel),
        media_type="image/png",
        filename=f"{stem}_nobg.png",
        headers=headers,
    )


@app.post("/segment/json")
async def segment_json(
    file: UploadFile = File(...),
    model: str = Form(default="birefnet"),
    threshold: float = Form(default=0.5, ge=0.0, le=1.0),
    refine: bool = Form(default=True),
):
    """Same as /segment but returns JSON with URL paths instead of the file directly.

    Useful when the caller wants to display results in a browser without
    downloading the file.
    """
    image = await _read_image(file)
    result, elapsed_ms, _, rgba_rel, mask_rel = await _run(image, model, threshold, refine)
    return JSONResponse({
        "model": model,
        "width": result.image.shape[1],
        "height": result.image.shape[0],
        "processing_ms": round(elapsed_ms, 1),
        "rgba_url": f"/outputs/{rgba_rel}",
        "mask_url": f"/outputs/{mask_rel}",
    })
