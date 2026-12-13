# GPU jobs and Claude Code execution handoff

> **Update 2026-10-20.** Executable entry points, a single launcher for Kaggle/Colab/Lightning
> (`gpu_jobs/run_job.sh`, `gpu_jobs/gpu_job_launcher.ipynb`), pinned and hash-checked data
> downloads, per-job requirements and an approval gate now exist. See `gpu_jobs/README.md` and
> `docs/audits/gpu_jobs.json` (schema v2), which supersede the readiness column below. FIN-01 has completed an approved
> Kaggle T4 smoke run and full run; see `FIN01_RESULTS_2026-10-20.md`.

> **Update 2026-12-13.** PEFT-07C is complete: matched LoRA and QLoRA runs of 300 and 600 steps on one
> Kaggle T4, scored on 651 held-out prompts. Results are in `07-lora-qlora-finetuning/README.md` and run
> records in its `GPU_RUNBOOK.md`. The DIFF-08 eyewear pilot is recorded in
> `08-diffusion-lora-product-images/README.md`. The status line below is historical.

**Status (2026-10-21): FIN-01 FULL RUN RECORDED; other GPU jobs remain pending.** FIN-01 results and limitations are recorded in `FIN01_RESULTS_2026-10-20.md`; further GPU work requires owner approval. Work from `audit/nine-projects-2026-10`, not `main`. Do not run heavy training on the local Mac.

## GPU workload inventory (all nine projects)

| Project | GPU need | Job | Existing entry point | Readiness |
|---|---|---|---|---|
| 01 Financial sentiment distillation | Training recommended | FIN-01: FinBERT teacher/student distillation; compare pruned-only student and teacher | `notebooks/02_Model_Pruning.ipynb`, `notebooks/03_Knowledge_Distillation.ipynb` | Notebook exists; **not** verified as unattended cloud job |
| 02 Enterprise NL2SQL | Not required | CPU local-model (Ollama) held-out execution evaluation; done for Llama 3.2 3B | `generate_predictions.py`, `execution_eval.py` | No GPU job; further models need approval |
| 03 Bank customer risk | Not required | CPU baseline and leakage evaluation | `raw_feature_baseline.py` | No GPU job |
| 04 Data analyst agent | Not required | CPU/API evaluation; sandbox untrusted agent code before use | `run_safe_baseline.py` | No GPU job |
| 05 Medical RAG | Optional | MED-05: dense embedding/index construction and frozen retrieval/generation comparison | `retrieval_baseline.py` for CPU BM25 | **GPU implementation missing**; prepare only after dataset/provenance review |
| 06 LangSmith summarization | Optional | SUM-06: T5-base, FLAN-T5-base and T5-CNN/DM generation on the frozen 500-article test sample | `scripts/generate_summaries.py`; `scripts/score_predictions.py` for scoring | Launcher prepared and dry-validated (stubbed, no inference); **not** run on a GPU; approval required |
| 07 LoRA/QLoRA | **Required** | PEFT-07A: LoRA 1B; PEFT-07B: QLoRA on the same 1B base; PEFT-07C: matched comparison | `scripts/peft_job.py`; hosted launcher `scripts/kaggle_peft_full.py` | **Matched comparison completed** at 300 and 600 steps (Kaggle T4, 2026-12-07 and 2026-12-12); the original notebooks remain unverified |
| 08 Diffusion LoRA | **Required** | DIFF-08: SDXL LoRA product training, base-vs-adapter generation | `scripts/train.py`, `scripts/infer.py` | **BLOCKED:** licensed candidates validated; identity/style task definition and GPU approval pending |
| 09 Product segmentation | GPU for model inference; training optional | SEG-09A: pretrained model held-out inference; SEG-09B: optional fine-tuning if suitable labeled masks | `scripts/evaluate.py`, `scripts/run_inference.py` | No training job implemented; model support/weights require verification |

## Required procedure for Claude Code

1. Checkout audit branch and record commit SHA; inspect each job's code, config, dependencies and model/data licenses. Never copy tokens into source files or logs.
2. Start with CPU-only smoke tests and dataset integrity checks. **Do not start GPU jobs on the local machine.** Choose Kaggle, Google Colab or Lightning AI based on actual quota and GPU memory; no provider availability is assumed.
3. Implement missing standalone hosted job entry points as needed. For each job, provide `--help`, `--dry-run` or preflight, pinned environment/lockfile, seed, input schema, dataset hash, model revision, train/validation/test separation, checkpoint output, resumability, and metrics JSON. Do not claim a job is executable until smoke-tested.
4. Upload/attach datasets only when usage rights permit. Keep the test split sealed until all training and checkpoint selection are complete. Verify no exact/near duplicates cross splits.
5. First execute a **short remote GPU smoke run**, confirm checkpoints, logs and artifact retrieval, then explicitly request approval before long/full training if there are fees or material resource use.
6. Save a run manifest containing host, accelerator model, start/end times, revision SHA, seed, model IDs, dataset hash and split counts, environment versions, config hash, training duration, peak VRAM, checkpoint path and failures. Mark every unexecuted metric `NOT_RUN`.
7. Run matched held-out evaluations; include base/teacher baselines, sample count, per-example predictions, uncertainty where appropriate, and qualitative failure cases. No fabricated improvements or hardware estimates.
8. Commit only code/config/docs/results metadata, not weights, private datasets, credentials or large generated images. Link actual remote run artifacts and update the audit status only after verified evidence.

## Per-job acceptance criteria and commands

### FIN-01 — Distillation (GPU training)

Project: `01-financial-sentiment-distillation`. Install its `requirements.txt` on a hosted GPU; inspect `02_Model_Pruning.ipynb` and `03_Knowledge_Distillation.ipynb` before execution. The notebooks are **interactive entry points**, not proven headless launchers. Claude Code must extract/repair a deterministic train/eval script or cloud notebook and test it on a tiny subset first. Compare unchanged FinBERT teacher, pruning-only student, and distilled student. Use a **genuinely independent** financial-sentiment test set; the existing 453-example split is insufficient to establish external generalization. Score external predictions with `external_holdout_eval.py` only after reviewing its input contract.

### MED-05 — Dense retrieval (optional GPU)

Project: `05-medical-rag-assistant`. First establish lawful, provenance-tracked MedQuAD documents and source-disjoint relevance labels. Implement an embedding/indexing job, record embedding model/version and indexing parameters, and compare to the CPU BM25 baseline using `run_retrieval_baseline.py`. Generation and clinical-safety assessments are separate tasks. Do not infer medical validity from retrieval metrics.

### SUM-06 — T5 inference (optional GPU)

Project: `06-llm-evaluation-langsmith`. `bash gpu_jobs/run_job.sh SUM-06` generates on the frozen sample `results/cnndm_test_sample_seed0_n500.ids.txt` (smoke: its first 8 articles via `--limit 8`, scored as `smoke_not_evidence`) with pinned revisions `t5-base@a9723ea`, `google/flan-t5-base@7bcac57` and `flax-community/t5-base-cnn-dm@ca9588f`, the same prompt, a 512-token input budget and identical explicit decoding. It always passes `--resume`: a first run starts fresh, and a rerun of the same `RUN_ID` continues per-model checkpoints only if ids, models, resolved revisions, decoding, prompt template (SHA-256) and batch size all match. Whole-file checkpoint writes use atomic replacement (no partial file is visible; a directory-fsync failure after replacement leaves the new file in place, with uncertain crash durability). Scoring uses `scripts/score_predictions.py --ids …` (stemmed `rouge-score` ROUGE-1/2/Lsum, 95% bootstrap CIs, paired differences to Lead-3 and between models, exact frozen-id coverage, truncation and failure counts); `offline_eval.py` remains an unstemmed LCS cross-check and its ROUGE-L is not ROUGE-Lsum. The sample has zero measured train/validation overlaps in four categories, but model-training contamination is unresolved; the two T5 checkpoints differ in lineage, so their gap is not a fine-tuning effect; ROUGE does not establish factual correctness. GPU is for generation only. Requires owner approval; FLAN-T5 (~990 MB) downloads on the host.

### PEFT-07A/B/C — LoRA and QLoRA (GPU training)

Project: `07-lora-qlora-finetuning`. **Completed.** The matched comparison uses `scripts/peft_job.py` on one `Llama-3.2-1B-Instruct` base, hosted through `scripts/kaggle_peft_full.py`. `GPU_RUNBOOK.md` has the data preparation commands, protocol, run records and hashes. Both methods selected step 250 of 600, and validation loss rose afterwards, so longer training at these settings is not useful. The test partition has been scored in two runs; use validation only for further tuning. The notebooks' 1B LoRA and 8B QLoRA comparison is **not controlled** and supports no causal claim.

Use secrets manager for gated Hugging Face access. Quantized CUDA dependencies may not work on Apple MPS.

### DIFF-08 — SDXL product LoRA (GPU training)

Project: `08-diffusion-lora-product-images`. See `GPU_RUNBOOK.md`. **Do not run until the owner selects identity or style adaptation and approves compute.** Licensed candidates and provenance are documented in `08-diffusion-lora-product-images/INTEGRATION_HANDOFF_2026-10-26.md`. Verify metadata column names: splitter expects `image_path` and `product_id`; current YAML uses `file_path` and `caption` — align the contracts before running. Inspect and repair `scripts/train.py`, `scripts/dataset_loader.py`, validation/checkpoint code and dependency versions. Prepare split:
```bash
python scripts/split_products.py --metadata data/metadata.csv --output-dir data/splits --seed 42
```
Use **train products only** in the training config. Hosted entry point, **not yet validated**:
```bash
accelerate launch scripts/train.py --config configs/lora_config.yaml
```
The config currently specifies `torch_dtype: float32` and `mixed_precision: no` for MPS; set a tested CUDA configuration for the actual hosted GPU. Do not silently swap SDXL for SD 1.5: the trainer is SDXL-specific. Compare frozen SDXL base and LoRA with matched seeds/prompts under the approved task; unseen-product style adaptation cannot establish unseen-product identity reproduction; record CLIP, blind human preference, product fidelity and memorization checks.

### SEG-09 — Segmentation inference and optional training

Project: `09-product-image-segmentation`. First validate actual pretrained weights and wrapper implementations. Run `scripts/evaluate.py` on product-disjoint labeled masks and compare deterministic baselines to implemented models. Record IoU, Dice, boundary/alpha metrics and throughput. **Do not claim U²-Net or MODNet training is supported** unless a real trainable pipeline, loss, optimizer, checkpoint resume and labeled-mask dataset are implemented and smoke-tested. Segmentation inference on GPU is not itself GPU training.

## Completion statuses

- Job inventory and Claude Code handoff: **DOCUMENTED**.
- Hosted executable launchers for all jobs: **NOT VERIFIED**.
- Remote smoke tests: **NOT RUN**.
- Full GPU training: **NOT RUN**.
- Held-out GPU model results: **NOT RUN**.

2026-10-26 local continuation: cached T5 CPU comparison completed (see the project results report); hosted SUM-06 and FLAN-T5 remain pending. Finegrain non-learned baselines are measured; BiRefNet box/full evaluation requires separate CPU/MPS/GPU approval. SEG-09 launchers remain blocked and execute no inference.
