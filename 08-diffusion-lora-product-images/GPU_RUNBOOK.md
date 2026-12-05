# SDXL LoRA for one eyewear product

The [frozen manifest](configs/eyewear_identity_v1.json) records the six
DreamBooth photos, attribution, source URLs and SHA-256 hashes. Train on
00–03, reserve 05 for visual identity review and exclude the letterboxed
04. Use the fixed final 120-step adapter. The reference stays on the
evaluation machine and is excluded from all training controls and decisions.

## CPU preparation

Run from the project directory with the original DreamBooth photo files.

```bash
python scripts/prepare_eyewear.py --photos /absolute/path/to/pink_sunglasses \
  --output /absolute/path/to/eyewear-run
```

This verifies the four training images and held-out reference against the
frozen hashes, then writes the training-only CSV, pinned adapter config and
the common prompt file. The paired comparison uses three prompts, seeds 42
and 43, 512 px output, 20 denoising steps and guidance scale 7.5.

Use the 54-image development metadata from the 10 subjects marked
`development` in the [subject registry](configs/identity_subject_registry_v1.json).
Build the CSV with the DreamBooth photo paths and `product_id`, then run:

```bash
python scripts/embedding_check.py controls --metadata /path/to/development.csv \
  --holdout-csv /path/to/db_pink_sunglasses.csv --output /path/to/copy-controls.json
```

The deliberately transformed copies test sensitivity. The 0.98 exploratory
threshold is a visual-review cue with limited sensitivity to rotations and
crops.

## Single-T4 Kaggle stage

The [archived smoke](results/identity_gpu_smoke_2026-11-08/execution_record.json)
exercised the same 512 px SDXL revision, 4-rank UNet adapter, fp16 training,
checkpoint resume, adapter reload and paired inference on a development
subject. It used 7.99 GB peak allocated training memory. Four initial updates
took 20.1 seconds, about five seconds per update including checkpoint work.
The 120-step pilot projects to roughly 10 minutes for training at that rate.
Allow up to 30 minutes total for startup, model downloads, training and paired
inference. Reserve one T4 and cap the Kaggle job at 1,800 seconds.

The private input ZIP contains the project source, requirements, frozen configs
and the four licensed training images. The worker verifies the frozen image
hashes and the T4, then invokes `scripts/train.py` and `scripts/infer.py`.
Submit the staged private kernel and dataset after approval. Keep the
reference views, generated grids, images and adapter weights outside Git.

## CPU evaluation after generation

```bash
python scripts/score_clip.py --run-dir /path/to/pairs \
  --output /path/to/clip-scores.json
mkdir /path/to/screen-input
ln -s /path/to/pairs/base_*.png /path/to/pairs/lora_*.png /path/to/screen-input
python scripts/embedding_check.py screen --generated /path/to/screen-input \
  --training-csv /path/to/train.csv --threshold 0.98 --output /path/to/copy-flags.json
```

Verify the paired seeds, prompts and image hashes against `pairs.json`.
Review paired columns with hidden model labels if possible. For each pair,
record frame geometry, thin metal rim, lens tint and bridge agreement with
the held-out view. Record requested background and angle, malformed or
missing parts, and similarities to a particular training photo such as
identical reflections or background elements. CLIP cosine is a prompt
alignment diagnostic. Report suspected copying with the nearest training
view and visible evidence. Record the SHA-256 of each retained artifact.

## Eyewear pilot execution record

Kaggle expanded the staged private ZIP into files. The submitted launcher
expected an intact archive and exited before model loading. It produced no
adapter, training record or generated images. The execution record includes
the log timing, artifact hashes and shared quota readings.
[Eyewear pilot execution record](results/eyewear_pilot_2026-12-04/execution.json)

The corrected worker accepts an intact ZIP or Kaggle's expanded layout and
checks the file hashes from `DIFF08_EYEWEAR_FILE_HASHES` before using the
private input. The launched kernel is preserved as version 1. The corrected
worker was checked locally.
