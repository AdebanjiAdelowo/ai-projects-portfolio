# Hosted GPU jobs

**Status:** FIN-01 passed a hosted smoke run and one approved full run on a Kaggle T4 on 2026-10-20 (258 s, 0.07 GPU-h, peak 3.1 GiB; results in `docs/audits/FIN01_RESULTS_2026-10-20.md`). The matched three-seed KD/CE ablation also completed on 2026-10-22 in 634.56 seconds, peak 3,503 MiB; no demonstrated KD advantage (see `docs/audits/FIN01_KD_VS_CE_RESULTS_2026-10-22.md`). The matched PEFT-07 comparison completed on a Kaggle T4 at 300 steps (2026-12-07) and 600 steps (2026-12-12); results are in `07-lora-qlora-finetuning/README.md`. The DIFF-08 eyewear pilot is recorded in `08-diffusion-lora-product-images/README.md`. No other project has run on a GPU as part of this audit. "CPU-smoke-tested" means the
job's code path ran end to end on CPU with a tiny model or a handful of examples, not that it
works on a given GPU host. A job becomes GPU-READY only after a hosted smoke run succeeds.

**Approval gate.** Full runs need the repository owner's approval of the job, platform, dataset
and budget. `run_job.sh` refuses `MODE=full` unless `APPROVED=yes` is set. Do not run training
on the owner's laptop.

## How to run

**Private repository.** The GitHub repo is private, so a hosted runtime cannot `git clone` it
anonymously. Without putting a GitHub token on the host, create a bundle locally and attach it as a
*private* dataset (Kaggle) or upload it (Colab/Lightning):

```bash
git bundle create ai-projects-portfolio-<sha>.bundle audit/nine-projects-2026-10
kaggle datasets create -p <dir with the bundle and dataset-metadata.json>   # private by default
# on the host: git clone <bundle> repo && git -C repo checkout <sha>
```

The FIN-01 smoke run (2026-10-20) used this route; see `docs/audits/gpu_runs/`.


1. Open `gpu_jobs/gpu_job_launcher.ipynb` on Kaggle, Colab or Lightning AI with a GPU runtime.
   On Kaggle, enable Internet; add `HF_TOKEN` to the platform's secret store for gated models.
2. Set `JOB_ID`, keep `MODE = "smoke"`, pin `COMMIT` to the reviewed SHA, run all cells.
3. Inspect `run_env.json`, `pip_freeze.txt` and the job's JSON report. Record the run in
   `docs/audits/gpu_jobs.json` and mark the job GPU-READY only if the smoke run succeeded.
4. After approval, rerun with `MODE = "full"` and `APPROVED = "yes"`.

Or from a terminal on the host: `MODE=smoke bash gpu_jobs/run_job.sh <JOB_ID>`.

`fetch_data.sh` downloads every input at a pinned revision and checks its SHA-256 before use;
a mismatch stops the job. Inputs and weights are never committed.

## Persistence and recovery

| Platform | Output root (default) | Survives | Notes |
|---|---|---|---|
| Colab | `/content/drive/MyDrive/ai-portfolio-runs` when Drive is mounted, else `/content/runs` | runtime resets (Drive only) | sessions are preemptible; mount Drive |
| Kaggle | `/kaggle/working/runs` | only when the notebook version is saved | 12 h session limit; save a version to keep outputs |
| Lightning AI | `/teamspace/studios/this_studio/runs` | Studio restarts | persistent Studio disk |

Each run writes to `<root>/<JOB_ID>/<RUN_ID>`. To resume after a disconnect, rerun with the same
`RUN_ID`: PEFT-07 resumes from its latest `checkpoint-N` (bit-exact on the CPU smoke test),
DIFF-08 from `resume_from_checkpoint: latest` (bit-exact on CPU), FIN-01 from `last_epoch.pt`.
SUM-06 resumes from validated per-model checkpoints (the launcher always passes `--resume`;
changed ids, models, revisions, decoding, prompt template or batch size are refused). MED-05 is
inference only and simply reruns.

## Jobs

Resource figures are **estimates** for planning, not measurements; replace them with the
smoke run's `peak_vram_gb`, runtimes and disk use.

| Job | What it runs | CPU-smoke-tested | Estimated GPU / time (full) | Main blocker |
|---|---|---|---|---|
| FIN-01 | FinBERT layer-drop + KD; test once; external tweets paired with the teacher | yes; GPU smoke and **full run passed** (Kaggle T4: 258 s kernel, peak 3.1 GiB) | measured: 0.07 GPU-h | further runs need approval |
| PEFT-07A | LoRA on `meta-llama/Llama-3.2-1B-Instruct`, held-out NLL | yes (tiny random Llama); **full runs passed** | measured on T4: 42 min for 300 steps, 75 min for 600; peak 11.27 GB | gated model access; further runs need approval |
| PEFT-07B | QLoRA (4-bit NF4) on the same base | code path only (bitsandbytes needs CUDA); **full runs passed** | measured on T4: 29 min for 300 steps, 54 min for 600; peak 4.92 GB | bitsandbytes on host; further runs need approval |
| PEFT-07C | 07A and 07B with identical data, steps, seed | as above; **completed** through `scripts/kaggle_peft_full.py` | measured with setup and test evaluation: 79 min for 300 steps, 136 min for 600 | as above; `run_job.sh` still expects the original data snapshot |
| SUM-06 | T5-base, FLAN-T5-base, T5-CNN/DM (pinned) on the frozen 500-article test sample | yes: 8 articles with the two cached T5 models, before checkpointing was added (smoke only); FLAN-T5 never run; launcher dry-validated with stubs | T4; ~15-30 min | approval; ~990 MB FLAN-T5 download on the host |
| MED-05 | larger dense encoders on LiveQA-Med (MiniLM already measured on CPU) | yes (full MiniLM run on CPU) | optional; T4 | choose encoder; approval |
| DIFF-08 | SDXL LoRA, product-disjoint, validation-loss checkpointing | yes (tiny random SDXL) | 24 GB recommended (L4/A10G/A100) at 1024 px; 512-768 px on 16 GB; hours | licensed product images; approval |
| SEG-09A/B | real-image segmentation benchmark / fine-tuning | no | T4 | no licensed, labelled product-mask set approved |
