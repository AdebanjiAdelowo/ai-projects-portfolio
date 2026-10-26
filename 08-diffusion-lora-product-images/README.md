# 08: Diffusion LoRA Fine-Tuning on Product Images

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview

LoRA fine-tuning of a Stable Diffusion model on a curated product image dataset (eyewear / e-commerce photography). Demonstrates domain adaptation of a generative diffusion model with minimal compute, training only low-rank adapter weights on top of a frozen base model.

The pipeline is designed to produce a LoRA checkpoint that steers SDXL or SD 1.5 toward consistent, on-brand product imagery when prompted with a trigger token.

**Status:** the curation, training, inference, and evaluation code (scripts and notebooks below) is implemented and configured, but the training run itself has not been executed against a real image dataset in this repository. `data/` currently holds only a metadata schema and sample CSV, and `results/results_template.md` is an unfilled template, not a results writeup.

---

## Project Scope

| Dimension | Decision |
|---|---|
| Task | Text-to-image domain adaptation via LoRA |
| Base model | SDXL 1.0 (primary) · SD 1.5 (low-VRAM fallback) |
| Domain | Eyewear product photography |
| Dataset size | 80–150 high-quality images |
| Captioning | BLIP-2 auto-caption + manual trigger word prefix |
| Training | diffusers + PEFT · 1000–3000 steps · ~2–4h on T4 |
| Deliverables | LoRA weights · before/after grids · inference notebook |

**Why this scope:** 100 images × 1000 steps runs in under 4 hours on a free T4 (Kaggle/Colab). SDXL produces commercially presentable quality; SD 1.5 is the fallback if VRAM is constrained.

---

## Key Skills Demonstrated

- LoRA adapter injection into U-Net cross-attention layers
- Dataset curation pipeline: filtering, aspect-ratio normalization, deduplication
- Automated captioning with BLIP-2 + structured trigger-word schema
- diffusers `DreamBoothTrainingArguments` / custom training loop
- Before/after qualitative comparison and CLIP-score quantitative evaluation
- ComfyUI integration for end-to-end generation workflow documentation

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| Fine-tuning | `diffusers` · `peft` · `accelerate` |
| Captioning | `Salesforce/blip2-opt-2.7b` |
| Image processing | Pillow · OpenCV |
| Evaluation | `open_clip` (CLIP score) · visual inspection |
| Logging | Weights & Biases |
| Workflow UI | ComfyUI |

---

## Repository Structure

```
08-diffusion-lora-product-images/
├── configs/
│   └── lora_config.yaml          # Training hyperparameters
├── data/
│   └── metadata_schema.json      # Caption + metadata format
├── scripts/
│   ├── curate_dataset.py         # Filtering, resizing, dedup
│   ├── generate_captions.py      # BLIP-2 auto-captioning
│   ├── train.py                  # Training launcher
│   ├── dataset_loader.py         # PyTorch dataset class
│   └── infer.py                  # Inference + comparison grid
├── notebooks/
│   ├── 01_dataset_curation.ipynb
│   ├── 02_training_workflow.ipynb
│   ├── 03_inference_comparison.ipynb
│   └── 04_results_analysis.ipynb
├── comfyui/
│   └── comfyui_notes.md          # ComfyUI workflow setup and documentation
├── results/
│   └── results_template.md       # Structured results writeup
├── requirements.txt
└── README.md
```

---

## Notebooks

| Notebook | Covers |
|---|---|
| [01_dataset_curation.ipynb](notebooks/01_dataset_curation.ipynb) | Image pipeline: filter → resize → deduplicate → caption → export |
| [02_training_workflow.ipynb](notebooks/02_training_workflow.ipynb) | End-to-end training from config → checkpoint → validation |
| [03_inference_comparison.ipynb](notebooks/03_inference_comparison.ipynb) | Base vs. fine-tuned side-by-side generation on held-out prompts |
| [04_results_analysis.ipynb](notebooks/04_results_analysis.ipynb) | CLIP score, failure analysis, training curve, honest limitations |

---

## Setup

```bash
pip install -r requirements.txt
```

Set environment variables:

```bash
export HF_TOKEN=your_huggingface_token
export WANDB_API_KEY=your_wandb_key        # optional but recommended
```

Recommended compute: **NVIDIA T4 16GB** (Kaggle free tier) or **A100 40GB** (Colab Pro). CPU-only is not viable for training.

---

## Training Quick Start

### Product-disjoint path (use for any held-out evaluation)

```bash
# 1. Manifest with product_id, licence and attribution per image, then validate it
python scripts/build_dreambooth_manifest.py --dataset-dir <dreambooth>/dataset \
  --subjects pink_sunglasses --output data/curated_products.csv
python scripts/validate_metadata.py --metadata data/curated_products.csv --trigger sks --min-views 4

# 2. Split by product, never by image; write the train/val-only trainer CSV
python scripts/split_products.py --metadata data/curated_products.csv --output-dir data/splits \
  --training-metadata data/metadata.csv --check-image-content --seed 42

# 3. Train on data/metadata.csv (train and validation products only)
accelerate launch scripts/train.py --config configs/lora_config.yaml

# 4. Matched base/LoRA comparison in a new run directory
python scripts/make_eval_prompts.py identity --class-noun glasses --output-dir results/eval_prompts/pink_sunglasses
python scripts/infer.py \
  --base_model stabilityai/stable-diffusion-xl-base-1.0 \
  --lora_weights outputs/lora_weights/ \
  --prompts_file results/eval_prompts/pink_sunglasses/lora_prompts.txt \
  --base_prompts_file results/eval_prompts/pink_sunglasses/base_prompts.txt \
  --run_dir results/runs/<YYYY-MM-DD>_<subject>_<run-id> --seed 0 --num_images 4
```

`infer.py` refuses an existing `--run_dir`, so earlier grids, images and `pairs.json` are never overwritten.

### Folder-of-images tools: known hazards

`curate_dataset.py` and `generate_captions.py` work on a plain folder of images and do not know which images show the same product. Do not use their output for product-disjoint or held-out evaluation.

- **Per-image caption split.** `generate_captions.py --split image` assigns train and validation per image at random, so views of one product land in both splits and validation loss sees trained products. The flag is required and prints a warning. Use `--split none`, add a `product_id` column, then run `split_products.py`.
- **Duplicate filenames.** `curate_dataset.py` writes each output under the source file's bare name. Inputs sharing a filename in different folders, or outputs that already exist, stop the run before anything is written; rename inputs or choose a new `--output`. It also records no source or licence, and its pHash filter removes near-duplicates within a product as well as across products.

```bash
python scripts/curate_dataset.py --input data/raw/ --output data/processed/
python scripts/generate_captions.py --image_dir data/processed/ --output data/captions.csv \
  --trigger_word "sks eyewear" --split none
```

---

## Results

No training run has been executed in this repository yet, so there are no measured CLIP scores or comparison grids to report here. `notebooks/04_results_analysis.ipynb` and [results/results_template.md](results/results_template.md) define the report format (CLIP score, style-consistency rating, before/after grids, training curve, failure analysis) to be filled in once a run completes on real product images.

---

## Limitations

- Dataset size (80–150 images) constrains generalization; model memorizes rather than learns broad distribution.
- Trained on free-tier GPU; no hyperparameter sweep performed.
- No automated perceptual metric (FID) computed: requires a reference dataset of sufficient size.
- ComfyUI workflow tested locally; not deployed as a service.

---

## ComfyUI Integration

A complete ComfyUI workflow is documented in [comfyui/](comfyui/) covering:
- Loading the LoRA checkpoint alongside the base SDXL model
- Prompt conditioning for product photography variations
- Batch generation for style consistency review

See [comfyui/comfyui_notes.md](comfyui/comfyui_notes.md) for setup and workflow explanation.

---

## Key Concepts

### LoRA in Diffusion Models
In diffusion U-Nets, LoRA injects trainable low-rank matrices into cross-attention layers:

```
W' = W + α · (A · B)   where A ∈ R^(d×r), B ∈ R^(r×k), r << d
```

Only `A` and `B` are trained, typically <0.5% of total parameters. The frozen base model's general image knowledge is preserved; the adapters steer it toward the target domain.

### Trigger-Word Captioning
Captions follow the pattern:

```
"a photo of sks eyewear [auto-generated scene description]"
```

`sks` is an arbitrary rare token used as a domain identifier. At inference, including `sks eyewear` in the prompt activates the learned style.
