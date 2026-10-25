# Product Image Segmentation and Matting Pipeline

> Automated background removal for e-commerce product photography: comparing BiRefNet, U²-Net, and MODNet behind a FastAPI demo.

[![CI](https://github.com/adebanjiadelowo/ProductImageSegmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/adebanjiadelowo/ProductImageSegmentation/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Motivation

Clean, transparent-background product images are a core requirement in e-commerce, eyewear, and lifestyle photography. Manual masking in Photoshop is slow and expensive at scale. This project compares several deep learning approaches for fully automated product segmentation and matting, with emphasis on edge quality, soft alpha accuracy, and deployment readiness.

The pipeline accepts a single product image and produces:
- A binary or soft **segmentation mask**
- A transparent-background **RGBA composite** (PNG with alpha channel)
- Quantitative evaluation metrics against ground-truth annotations

**Implementation scope:** BiRefNet is the only implemented model (pinned Hugging Face revision). The U²-Net, MODNet and SAM 2 wrappers are interface stubs whose `load()` raises `NotImplementedError`; the API answers 501 for `model=u2net`, and MODNet and SAM 2 are not exposed. The API test suite uses mocked models, so it covers request handling, not segmentation accuracy.

---

## Architecture

```
Input Image
    │
    ▼
┌─────────────────────┐
│   Preprocessing      │  resize + letterbox padding + normalize
└────────┬────────────┘
         │
    ┌────▼────┐
    │  Model   │  BiRefNet | U²-Net | MODNet | SAM2 (stretch)
    └────┬────┘
         │  raw soft mask [0, 1]
    ┌────▼──────────────┐
    │  Mask Refinement  │  remove small components → morphological close
    │                   │  → fill holes → guided filter → smooth edges
    └────┬──────────────┘
         │
┌────────▼──────────────┐
│     Outputs            │
│  • mask.png            │  grayscale alpha mask
│  • product_nobg.png    │  RGBA transparent composite
│  • eval/results.json   │  per-model metrics
└───────────────────────┘
```

---

## Models Compared

| Model | Architecture | Input Size | Strengths | Notes |
|-------|-------------|-----------|-----------|-------|
| **BiRefNet** | Transformer (Swin-B) | 1024×1024 | High accuracy, fine edge detail | Loads from HuggingFace, no manual download |
| **U²-Net** | Nested U-Net CNN | 320×320 | Fast, lightweight, salient object | ~176 MB weights, great baseline |
| **U²-Netp** | Lightweight U²-Net | 320×320 | 4 MB, API-friendly | Some quality trade-off vs U²-Net |
| **MODNet** | Mobile + semantic branches | 512×512 | Soft alpha, fine hair/edge detail | Designed for matting, not just segmentation |
| **SAM 2** *(stretch)* | Transformer + memory | Variable | Best generalization, interactive | Requires prompts or auto-mode |

---

## Dataset

Held-out evaluation uses [Finegrain Product Masks Lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) (MIT licence): 120 pixel-accurate binary masks over 103 product images (user photos, lifestyle shots and packshots), pinned to revision `17c618f`.

Each mask marks one chosen object (one product among several, sometimes the hanger a garment hangs on), not all foreground. Methods are therefore scored box-conditioned: each sees the target's bounding box plus a 5% margin, as the dataset publisher did for unconditional models. Rows from the same or near-duplicate images are resampled together for confidence intervals. The full protocol, mask audit and training-overlap check are in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

```bash
python scripts/prepare_finegrain.py --out data/finegrain_lite_v2   # 118 MB, git-ignored
```

DIS5K, DUTS, HRSOD, UHRSD and HRS10K (including their test splits) are part of the published BiRefNet general-weights training data, so scores on them are not held-out results for this model.

For a custom folder of images and masks, `scripts/evaluate.py` matches files by stem (`glasses_01.jpg` with `glasses_01.png`, white foreground on black).

---

## Evaluation Metrics

| Metric | Type | Direction | What it measures |
|--------|------|-----------|-----------------|
| **IoU** | Segmentation | ↑ higher | Overlap between predicted and GT mask |
| **Dice** | Segmentation | ↑ higher | Harmonic mean of precision/recall |
| **Boundary F1** | Segmentation | ↑ higher | Accuracy at mask edges specifically |
| **MAD** | Matting | ↓ lower | Mean Absolute Difference of soft alpha |
| **MSE** | Matting | ↓ lower | Mean Squared Error of soft alpha |
| **Gradient Error** | Matting | ↓ lower | Detail preservation in alpha map |
| **Connectivity** | Matting | ↓ lower | Topological correctness (no missing regions) |

---

## Results

Box-conditioned protocol, 120 target masks, mean with 95% cluster-bootstrap interval (102 image clusters), threshold 0.5, no refinement. Measured on CPU; latency is wall-clock on a shared laptop and only indicative.

| Method | IoU | Dice | Boundary F1 | MAE | Median ms |
|---|---|---|---|---|---|
| Whole box as foreground | 0.478 [0.449, 0.509] | 0.624 [0.595, 0.653] | 0.035 [0.019, 0.052] | 0.152 | 6 |
| Centre rectangle (70%) | 0.547 [0.519, 0.574] | 0.687 [0.659, 0.714] | 0.200 [0.176, 0.227] | 0.084 | 6 |
| GrabCut (box-initialised) | 0.784 [0.744, 0.823] | 0.856 [0.820, 0.889] | 0.727 [0.687, 0.766] | 0.035 | 604 |

These label-free baselines set the floor a learned model has to clear. BiRefNet has not yet been scored on this set; source data is in `results/`.

---

## Quick Start

### 1. Install dependencies

```bash
uv sync --group dev --extra model --extra data   # or: pip install -r requirements.txt
```

### 2. Get model weights

```bash
# BiRefNet: fetched from Hugging Face on first run (444 MB, pinned revision)

# U2Net (optional)
bash scripts/download_weights.sh
```

### 3. Run inference on a single image

```bash
python scripts/run_inference.py \
    --input path/to/product.jpg \
    --model birefnet \
    --output outputs/
```

Results are written to:
- `outputs/masks/<stem>_birefnetmodel_mask.png`
- `outputs/composites/<stem>_birefnetmodel.png` (transparent background)

### 4. Run batch inference

```bash
python scripts/run_inference.py \
    --input data/images/ \
    --model birefnet \
    --device cuda          # or mps (Apple Silicon) or cpu
```

### 5. Evaluate against ground truth

```bash
python scripts/evaluate.py \
    --image-dir data/images \
    --mask-dir  data/masks \
    --models    birefnet u2net \
    --save-outputs \
    --output    outputs/eval/results.json
```

Outputs a Markdown table you can paste directly into this README.

---

## FastAPI Demo

Only `model=birefnet` performs inference (the weights download on first use). Settings, all environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SEGMENTATION_OUTPUT_DIR` | `outputs/api` | where results are written and served from under `/outputs` |
| `SEGMENTATION_MAX_CONCURRENCY` | 1 | simultaneous inferences |
| `SEGMENTATION_MAX_PENDING` | 4 x concurrency | requests admitted at once; more receive 503 |
| `SEGMENTATION_OUTPUT_TTL_SECONDS` | 3600 | age after which result files are no longer served and are deleted (0 keeps them) |
| `SEGMENTATION_PRUNE_INTERVAL_SECONDS` | 300 | how often expired files are deleted in the background (0 disables) |

A result URL returns 404 once the file is older than the TTL, whether or not cleanup has run, and responses are sent with `Cache-Control: no-store`. Expired files are deleted at startup, every prune interval and before each segmentation, so while the server runs a file stays on disk for at most TTL plus the interval. Only files the API itself wrote are served under `/outputs`.

Uploads are limited to 10 MB and 40 megapixels, decoded only as JPEG, PNG or WebP, and rotated according to EXIF orientation. There is no authentication.

```bash
uvicorn api.main:app --reload
```

**Swagger UI:** http://localhost:8000/docs

### Remove background via curl

```bash
# Returns transparent PNG directly
curl -X POST http://localhost:8000/segment \
     -F "file=@product.jpg" \
     -F "model=birefnet" \
     -F "threshold=0.5" \
     --output result_nobg.png

# Returns JSON with file URLs (useful for browser frontends)
curl -X POST http://localhost:8000/segment/json \
     -F "file=@product.jpg" \
     -F "model=birefnet"
```

### Health check

```bash
curl http://localhost:8000/health
# {"status":"ok","loaded_models":["birefnet"]}
```

---

## Project Structure

```
ProductImageSegmentation/
├── src/
│   ├── data/           # I/O: load_image, load_mask, save_rgba, collect_pairs
│   ├── preprocess/     # Resize, padding, normalization, tensor conversion
│   ├── models/         # BiRefNet, U2Net, MODNet, SAM2 wrappers (common interface)
│   ├── inference/      # SegmentationPipeline: single image + batch
│   ├── postprocess/    # Morphology, hole-filling, guided filter, edge smoothing
│   ├── evaluation/     # IoU, Dice, MAD, gradient error, connectivity error
│   └── utils/          # Visualization: overlays, comparison grids, composites
├── api/
│   ├── main.py         # FastAPI app with /segment and /segment/json endpoints
│   └── schemas.py      # Pydantic request/response models
├── scripts/
│   ├── run_inference.py   # CLI: single image or batch
│   ├── evaluate.py        # CLI: model comparison with metrics table
│   └── download_weights.sh
├── configs/
│   ├── default.yaml    # Pipeline and postprocessing config
│   └── models.yaml     # Per-model hyperparameters and weight paths
├── tests/              # pytest suite: preprocessing, metrics, API (mocked)
├── notebooks/          # Exploratory notebooks for data and model analysis
├── outputs/            # masks/, composites/, eval/, visuals/
└── weights/            # Model checkpoints (gitignored)
```

---

## Limitations

- **CPU inference is slow**: BiRefNet runs at 1024×1024 and took 40 to 85 s per image on 4 threads of a shared Apple laptop CPU (peak memory 2.7 GB). A GPU is needed for interactive use.
- **No fine-tuning**: all models are used zero-shot. A domain-specific eyewear dataset would close the gap on glasses reflections and transparent lenses.
- **Transparent objects**: all methods struggle with glass lenses, clear packaging, and reflective surfaces where the foreground and background blend.
- **No video support**: SAM2's video memory module is not wired up in this pipeline.

---

## Future Work

- Fine-tune BiRefNet on an eyewear/glasses dataset
- Add SAM2 auto-mode as a fourth comparison model
- Build a minimal Gradio or Streamlit frontend for visual demos
- Add ONNX export for portable deployment
- Benchmark on GPU and add a speed vs. quality comparison
- Explore test-time augmentation (TTA) for mask stability

---

## References

- [BiRefNet](https://github.com/zhengpeng7/BiRefNet): Zheng et al., 2024
- [U²-Net](https://github.com/xuebinqin/U-2-Net): Qin et al., 2020
- [MODNet](https://github.com/ZHKKKe/MODNet): Ke et al., 2022
- [SAM 2](https://github.com/facebookresearch/sam2): Ravi et al., 2024
- [DIS5K Dataset](https://github.com/xuebinqin/DIS): Xin et al., 2022

---

## License

MIT License, consistent with the rest of this portfolio.
