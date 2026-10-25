# Product Image Segmentation — Dev Notes

## Project goal
Portfolio project comparing deep learning approaches for product background removal.
Target audience: AI Engineer / CV roles in e-commerce, eyewear, or generative AI.

## Running things

```bash
# Install (project uv env; add --extra model for torch/BiRefNet, --extra data for pyarrow)
uv sync --group dev --extra model --extra data

# Single image
python scripts/run_inference.py --input product.jpg --model birefnet

# Held-out evaluation (frozen protocol: EVALUATION_PROTOCOL.md; status: SESSION_NOTES_2026-10-24.md)
python scripts/prepare_finegrain.py --out data/finegrain_lite_v2   # refuses a non-empty dir
python scripts/evaluate_heldout.py --protocol box --methods grabcut birefnet --output results/<new>.json
# (--output must be new and outside data/; inputs are hash-verified first)

# API
uvicorn api.main:app --reload

# Tests (CPU, no network, no weights)
uv run pytest
```

## Model status
- BiRefNet: implemented; HF revision pinned in src/models/birefnet.py (cached locally, HF_HUB_OFFLINE=1 works)
- U2Net, MODNet, SAM2: stubs, load() raises NotImplementedError. Never describe them as working.

## Architecture decisions
- All models share BaseSegmentationModel interface — predict(image) → float32 mask
- Pipeline handles load-once / call-many lifecycle
- Mask refinement is optional (--no-refine flag) to isolate raw model quality; held-out eval uses raw output
- FastAPI caches loaded models in a module-level dict (per-model load locks), bounds admitted
  requests (503 beyond); /outputs serves only API-named files and 404s them past the TTL;
  expired files are pruned at startup, by a lifespan background task and per request

## Data conventions
- Images: RGB uint8 numpy arrays
- Masks: float32 [0, 1] arrays, 1.0 = foreground
- Ground truth masks: white foreground on black background
- Do not evaluate BiRefNet on DIS5K/DUTS/HRSOD/UHRSD/HRS10K: they are in its training data
- Image/mask pairs matched by filename stem
