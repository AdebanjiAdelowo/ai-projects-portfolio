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
    SEGMENTATION_OUTPUT_DIR         where API masks/composites are written and
                                    served from (default: <project>/outputs/api)
    SEGMENTATION_MAX_CONCURRENCY    simultaneous inferences (default: 1)
    SEGMENTATION_MAX_PENDING        requests admitted at once, running or waiting;
                                    more get 503 (default: 4 x concurrency)
    SEGMENTATION_OUTPUT_TTL_SECONDS age after which API outputs are no longer
                                    served and are deleted; 0 keeps them
                                    forever (default: 3600)
    SEGMENTATION_PRUNE_INTERVAL_SECONDS  how often a background task deletes
                                    expired outputs; 0 disables it (default: 300)

Output expiry: a result is never served once older than the TTL (checked on
every retrieval). Files are deleted at startup, every prune interval and before
each segmentation, so while the server runs a file stays on disk at most
TTL + interval. Files left by a stopped server are deleted at the next start.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import stat
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageOps

from src.inference.pipeline import PipelineResult, SegmentationPipeline
from src.models.birefnet import BiRefNetModel
from src.models.u2net import U2NetModel

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Anchored to the project, not the working directory, so importing the app
# from another directory does not scatter output folders. A directory of its
# own, because the API serves its result files from it and prunes them by age.
OUTPUTS = Path(os.environ.get(
    "SEGMENTATION_OUTPUT_DIR", Path(__file__).resolve().parents[1] / "outputs" / "api"))
OUTPUTS.mkdir(parents=True, exist_ok=True)
(OUTPUTS / "composites").mkdir(exist_ok=True)
(OUTPUTS / "masks").mkdir(exist_ok=True)


ALLOWED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")
# The client's Content-Type is not trusted: only these decoders are tried.
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# A 10 MB PNG can decode to hundreds of megapixels; refuse before decoding.
MAX_IMAGE_PIXELS = 40_000_000

# ---------------------------------------------------------------------------
# Model cache — lazy-loaded on first request, cached per model name
# ---------------------------------------------------------------------------

MODEL_FACTORIES = {
    "birefnet": lambda: BiRefNetModel(device="cpu"),
    "u2net": lambda: U2NetModel(device="cpu"),
}

_pipelines: dict[str, SegmentationPipeline] = {}
# One lock per model: a slow first load (BiRefNet can take minutes to download)
# must not stall requests for a model that is already loaded.
_load_locks = {name: threading.Lock() for name in MODEL_FACTORIES}
MAX_CONCURRENCY = max(1, int(os.environ.get("SEGMENTATION_MAX_CONCURRENCY", "1")))
_inference_slots = threading.BoundedSemaphore(MAX_CONCURRENCY)
# Each admitted request may hold a decoded image of up to MAX_IMAGE_PIXELS, so
# admission is bounded rather than letting a queue grow in memory.
MAX_PENDING = max(1, int(os.environ.get("SEGMENTATION_MAX_PENDING", 4 * MAX_CONCURRENCY)))
_pending = 0  # only touched on the event loop thread
OUTPUT_TTL_SECONDS = float(os.environ.get("SEGMENTATION_OUTPUT_TTL_SECONDS", "3600"))
PRUNE_INTERVAL_SECONDS = float(os.environ.get("SEGMENTATION_PRUNE_INTERVAL_SECONDS", "300"))
_clock = time.time  # wall clock; replaced in tests
# Only files this API writes: upload_<32 hex>_<model tag>[_mask].png
OUTPUT_NAME = re.compile(r"upload_[0-9a-f]{32}_[a-z0-9]+(_mask)?\.png")
OUTPUT_KINDS = ("composites", "masks")


def get_pipeline(model_name: str) -> SegmentationPipeline:
    """Return a loaded pipeline, caching it only once loading succeeds."""
    if model_name not in MODEL_FACTORIES:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
    with _load_locks[model_name]:
        if model_name not in _pipelines:
            pipeline = SegmentationPipeline(MODEL_FACTORIES[model_name](),
                                            output_dir=str(OUTPUTS))
            pipeline.load()
            _pipelines[model_name] = pipeline
        return _pipelines[model_name]


@contextmanager
def _admission():
    global _pending
    if _pending >= MAX_PENDING:
        raise HTTPException(status_code=503, detail="Server busy, retry later.",
                            headers={"Retry-After": "5"})
    _pending += 1
    try:
        yield
    finally:
        _pending -= 1


def _expired(mtime: float, now: float) -> bool:
    return OUTPUT_TTL_SECONDS > 0 and now - mtime > OUTPUT_TTL_SECONDS


async def _prune_periodically() -> None:
    while True:
        await asyncio.sleep(PRUNE_INTERVAL_SECONDS)
        try:
            await run_in_threadpool(prune_outputs)
        except OSError:  # e.g. output dir briefly unavailable; retry next interval
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(prune_outputs)  # leftovers from a previous process
    task = (asyncio.create_task(_prune_periodically())
            if PRUNE_INTERVAL_SECONDS > 0 and OUTPUT_TTL_SECONDS > 0 else None)
    try:
        yield
    finally:
        if task is not None:
            task.cancel()


def prune_outputs(now: float | None = None) -> int:
    """Delete API outputs older than the TTL; returns how many were removed.

    Same rule as retrieval: only regular files whose name matches OUTPUT_NAME.
    Symlinks (checked without following them), directories and any other
    name are left alone.
    """
    if OUTPUT_TTL_SECONDS <= 0:
        return 0
    now = _clock() if now is None else now
    removed = 0
    for sub in OUTPUT_KINDS:
        try:
            entries = list(os.scandir(OUTPUTS / sub))
        except FileNotFoundError:
            continue
        for entry in entries:
            if not OUTPUT_NAME.fullmatch(entry.name):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and _expired(info.st_mtime, now):
                    os.unlink(entry.path)  # unlink never follows a symlink
                    removed += 1
            except FileNotFoundError:  # pruned by a concurrent request
                pass
    return removed


def _decode(raw: bytes) -> np.ndarray:
    """Decode upload bytes to RGB, upright per EXIF orientation. Blocking."""
    try:
        with Image.open(io.BytesIO(raw), formats=ALLOWED_FORMATS) as pil_img:
            width, height = pil_img.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image has too many pixels.")
            # Phone photos store rotation in EXIF; segment what the user sees.
            upright = ImageOps.exif_transpose(pil_img)
            return np.array(upright.convert("RGB"), dtype=np.uint8)
    except HTTPException:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image.") from exc


async def _read_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB upload limit.")
    # Decoding a 40-megapixel image takes long enough to stall the event loop.
    return await run_in_threadpool(_decode, raw)


def _segment(image: np.ndarray, model: str, threshold: float, refine: bool,
             stem: str) -> PipelineResult:
    """Blocking model work; runs in a worker thread, never on the event loop."""
    prune_outputs()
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

app = FastAPI(
    lifespan=lifespan,
    title="Product Image Segmentation API",
    description="Remove backgrounds from product images using BiRefNet or U2Net.",
    version="0.1.0",
)


def _iter_file(handle):
    with handle:
        while chunk := handle.read(1 << 16):
            yield chunk


@app.get("/outputs/{kind}/{name}")
def get_output(kind: str, name: str):
    """Serve an API result unless it has expired; expired files are deleted."""
    if kind not in OUTPUT_KINDS or not OUTPUT_NAME.fullmatch(name):
        raise HTTPException(status_code=404, detail="Not found.")
    path = OUTPUTS / kind / name
    try:
        # O_NOFOLLOW: a symlink with an API name is not served (or followed).
        handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
    except OSError:  # missing, a symlink (ELOOP) or a directory
        raise HTTPException(status_code=404, detail="Not found.") from None
    # Check the opened file itself, so a concurrent prune cannot swap or truncate it.
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode):
        handle.close()
        raise HTTPException(status_code=404, detail="Not found.")
    if _expired(info.st_mtime, _clock()):
        handle.close()
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail="Not found.")
    return StreamingResponse(_iter_file(handle), media_type="image/png", headers={
        "Content-Length": str(info.st_size), "Cache-Control": "no-store"})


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
    with _admission():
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
    with _admission():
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
