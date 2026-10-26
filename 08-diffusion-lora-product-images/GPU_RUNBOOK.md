# Diffusion LoRA: remote GPU execution and evaluation

**Status:** preparation only. No real-data training or GPU inference has been executed in this audit.

## Prepare data (CPU)

Prepare a CSV with `image_path`, `product_id`, and caption fields. Product IDs must identify the same physical product across different views. Run from this project directory:

```bash
python scripts/split_products.py --metadata data/metadata.csv --output-dir data/splits --seed 42
```

Keep all test products completely unseen during fine-tuning, checkpoint selection, and prompt tuning. The splitter checks product IDs, not visual near-duplicates or duplicate products with different IDs; manually inspect those before finalizing splits. Do not use the test set for training or curation decisions.

## Hosted GPU options

- **Kaggle:** create a GPU notebook, import repository files and your authorized dataset, install requirements, and attach private credentials through Kaggle secrets.
- **Colab:** select a GPU runtime, install requirements, mount or upload authorized data, and store Hugging Face credentials in notebook secrets.
- **Lightning AI:** create a GPU Studio, obtain the repository and dataset, install dependencies, and monitor actual GPU memory usage.

Free-tier access and GPU availability are not guaranteed. No cloud job has been created by this runbook.

## Training

Review `configs/lora_config.yaml`, `scripts/train.py`, and the dataset loader against the installed versions before execution. Existing quick-start command:

```bash
accelerate launch scripts/train.py --config configs/lora_config.yaml
```

Point the training configuration at **train.csv only**. Use validation products for checkpoint selection. The repository currently has no real curated training images, so this command cannot produce a meaningful model until those data are supplied. The README's estimated runtime is not a verified measurement.

## Held-out evaluation

The evaluation target depends on the pending task decision (see `INTEGRATION_HANDOFF_2026-10-26.md`). Product-identity fidelity is measurable only for subject personalization, where each adapter is scored on its own subject; for category/style adaptation on unseen products, do not claim identity reproduction.

Use fixed prompts and random seeds to generate **base SDXL** and **LoRA-adapted SDXL** images for the same evaluation units, each run in a new `infer.py --run_dir`. Save outputs with paired IDs and generation settings. Evaluate at minimum:

1. CLIP text-image similarity for the identical prompts on base and LoRA outputs.
2. Human blind preference and product-identity fidelity; assess whether frames, lenses and logos are faithful.
3. Diversity and memorization checks against training images (near-duplicate image similarity).
4. Failure categories and paired before/after grids.

Record checkpoint hash, seed, guidance scale, scheduler, steps, resolution, runtime, peak VRAM, sample count, and any excluded cases. CLIP similarity is not proof of image quality or product fidelity.

## Evidence policy

Do not publish claims of improved image quality, runtime, or CLIP scores until generated artifacts and held-out measurements exist. The split tests are CPU-only; model training and generation belong on a hosted GPU.

## CPU metadata bridge (implemented; no training performed)

From the project directory, curate a CSV with `product_id,image_path,caption` (image paths must resolve on the remote worker). Run:

```bash
python scripts/split_products.py --metadata data/curated_products.csv --output-dir data/splits --training-metadata data/metadata.csv --seed 42
```

`data/splits/test.csv` stays **held out**. The exported `data/metadata.csv` contains only `train` and `val` rows and the `file_path,caption,split` columns required by `scripts/dataset_loader.py`. The conversion does not verify actual image readability, trainer dependencies, GPU memory, or model correctness. Keep the test partition outside training and prompt tuning. The default YAML metadata path already points to `data/metadata.csv`; remote smoke testing is still required.

## Trainer audit (2026-10-20): defects fixed and how they were verified

All checks below ran on CPU against a tiny randomly initialised SDXL-shaped
pipeline built by `scripts/make_tiny_sdxl.py` (no weights downloaded). They
verify code paths, not image quality; no GPU run has happened.

| Defect | Evidence before the fix | After |
|---|---|---|
| `CenterCrop` ran before `Resize` | 400x300 image whose product fills the outer thirds: 0% product pixels in the 64 px training crop | 57.8% (short side resized, then cropped) |
| Cosine LR schedule multiplied by `gradient_accumulation_steps` | LR still 0.933 of peak after all 20 optimizer steps | reaches 0.0 at the last step |
| `infer.py` used `load_lora_weights()` on PEFT-format output | 0 LoRA parameters injected, so "LoRA" images came from the base model | diffusers-format file saved with LoRA config; output equals the trained adapter (max abs diff 0.0, alpha/r scaling included) |
| `torch_dtype` other than `float16` became bfloat16; VAE in half precision | config value ignored | explicit `float32` / `float16` / `bfloat16`; VAE fp32 by default; LoRA weights fp32 |
| `resume_from_checkpoint` never read | no resume | resumes from `latest`; a run resumed at step 2 produces bit-identical adapter weights to an uninterrupted run (seedable sampler, dedicated loader generator, per-item augmentation seeds) |
| No held-out signal for checkpoint choice | val loader unused | fixed-noise validation denoising loss on validation products; best adapter kept in `best/` |
| SDXL size conditioning hard-coded to target size and crop (0, 0) | wrong `time_ids` | per-sample original size and crop offset |
| Validation sampled with DDPM at 30 steps, unseeded; `accelerator.log` without `init_trackers` | poor, non-comparable images; nothing logged | Euler sampler with a fixed seed; trackers initialised |
| `infer.py` hard-coded CUDA and fp16 | could not run elsewhere | `--device`, `--dtype`, CPU generator (same noise on any device) |

Also added: `split_products.py --check-image-content` (SHA-256 + dHash with a
colour-layout gate; byte-identical images across partitions always fail,
near-duplicates fail unless `--near-duplicates warn`), and
`scripts/memorization_check.py` for generated-vs-training near-copies.

Run the smoke test before any hosted job (CPU; measured 6 to 15 minutes on a shared, loaded machine). It last passed before `b068935`, which changed `infer.py` to `--run_dir`; rerun it, with approval, before relying on it:

```bash
TINY_SDXL_TOKENIZER_DIR=<dir with CLIP vocab.json + merges.txt> ACCELERATE_USE_CPU=true \
  pytest tests/test_train_smoke.py
```

**Still unverified until a GPU smoke run:** real SDXL memory use at 1024 px with
gradient checkpointing, fp16/bf16 numerics, the fp32-VAE + half-precision UNet
combination inside the validation pipeline, and throughput.

## Data validation and matched evaluation tools (2026-10-25; CPU only, no training)

- `scripts/build_dreambooth_manifest.py` and `scripts/build_abo_manifest.py` build
  curated CSVs with per-image licence, attribution and source URL. ABO
  `product_id` is the frame design, not the listing.
- `scripts/validate_metadata.py` rejects unlicensed, unreadable, undersized,
  untriggered or cross-product duplicate images before splitting.
- `scripts/make_eval_prompts.py` writes aligned LoRA/base prompt files for
  `infer.py --prompts_file/--base_prompts_file`; `infer.py` uses seed `seed + k`
  for image k of every prompt in both models and writes `pairs.json`.
- `scripts/embedding_check.py` is an exploratory embedding near-copy screen
  (pinned model revision, offline by default). Choose its threshold with
  `controls` on development products only; flags need human review, and an
  unflagged image is not shown to be free of memorization. dHash alone gives
  false positives on standardized catalogue poses.
- `infer.py --run_dir` must be a new directory; earlier runs are never overwritten.
- `max_train_steps` now sets the training length; `num_train_epochs` is ignored.
  `dataset.random_flip: false` is honoured.

Measured data checks and the open task-definition question are recorded in
`SESSION_NOTES_2026-10-25.md`. FID is not reported for these dataset sizes.
