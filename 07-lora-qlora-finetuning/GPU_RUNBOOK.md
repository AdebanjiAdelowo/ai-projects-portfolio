# LoRA / QLoRA remote GPU runbook

**Status:** preparation only. No GPU training, inference, benchmark, or memory measurement has been executed by this audit.

> **Update 2026-10-20.** Use `scripts/peft_job.py` (via `gpu_jobs/run_job.sh PEFT-07A|B|C`) instead of the notebooks. The notebooks train on the first 50 rows of a continuously edited, prompts-only dataset with empty responses and evaluate on a prompt that is training row 15, and they compare a 1B Instruct LoRA with an 8B base QLoRA, which is not a controlled comparison. The job pins the dataset revision, splits deduplicated prompts into train/validation/test (1,783 / 255 / 509), trains LoRA and QLoRA on the same base with identical settings, resumes exactly from checkpoints, and reports held-out NLL with a paired CI. Its CPU smoke test (random 2-layer Llama) passes; QLoRA's 4-bit path needs CUDA and is untested.

## 1. Prepare the immutable dataset split (CPU)

Export rows as JSONL with unique `id`, `prompt`, and `reference`.
Avoid private customer data and secrets. Run:

```bash
python heldout_eval.py split --input data/prompts.jsonl --output-dir data/splits --seed 42
```

Keep `data/splits/test.jsonl` isolated from training, checkpoint selection, and hyperparameter tuning. For instruction tuning, also use a validation subset of the training partition. The prompt-group split only catches exact normalized duplicates, not paraphrases or near-duplicates.

## 2. Select a GPU host

- **Kaggle:** create a GPU notebook, add this repository as a Kaggle dataset or import a source archive, and install dependencies. Never embed a Hugging Face token in code.
- **Google Colab:** select Runtime → Change runtime type → GPU. Clone/access the repository through an authorized mechanism, install requirements, and use notebook secrets for Hugging Face credentials.
- **Lightning AI:** start a GPU Studio, open a terminal, obtain repository access, and install dependencies in a dedicated environment.

GPU availability, free-tier eligibility, session duration, and model access vary. Check the provider's current quotas before starting.

## 3. Run the existing notebooks

Use `notebooks/lora_finetuning.ipynb` for the 1B LoRA experiment and `notebooks/qlora_finetuning.ipynb` for the 8B QLoRA experiment. Both require authorized access to their gated Meta model checkpoints. **Review the notebook cells before running**; this runbook does not certify they work on current library versions.

Do not assume the 8B QLoRA model fits any particular GPU. Start with batch size 1 and gradient accumulation, monitor actual peak allocated GPU memory, and stop on out-of-memory errors. Do not attempt large runs on the user's Apple Silicon laptop.

## 4. Compare fairly

Save base and fine-tuned generations for each **unchanged** held-out test prompt. Preserve generation settings (seed where supported, max tokens, sampling/temperature, tokenizer and prompt template). Export:

```json
{"id":"test-001","prompt":"...","reference":"...","predictions":{"base":"...","lora":"...","qlora":"..."}}
```

Then run on CPU:

```bash
python heldout_eval.py score --input outputs/heldout_predictions.jsonl --output outputs/heldout_metrics.json
```

If only some model variants were run, pass their names using `--models base lora`. Report evaluation sample count, model/checkpoint revisions, adapter configuration, tokenization, hardware, VRAM peak, duration, train/validation loss, and inference latency. Include qualitative task-success or human evaluation; token F1 alone is insufficient.

Do not publish results or claim improvements until the actual hosted runs and held-out comparisons are completed.
