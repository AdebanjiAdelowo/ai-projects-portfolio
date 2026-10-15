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

Use fixed prompts and random seeds to generate **base SDXL** and **LoRA-adapted SDXL** images for the same unseen test products. Save outputs with paired IDs and generation settings. Evaluate at minimum:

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
