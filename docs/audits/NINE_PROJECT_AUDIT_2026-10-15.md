# Nine-project scientific audit and remediation tracker

> **Superseded for status by [FINAL_AUDIT_2026-10-20.md](FINAL_AUDIT_2026-10-20.md)** (measured results, issue list, dataset provenance, GPU jobs). Kept as the original audit plan.
Date: 2026-10-15
Branch: audit/nine-projects-2026-10

## Evidence policy
- Existing README findings are preliminary documentary evidence, not independently reproduced results.
- Preserve historical numbers, configurations and datasets; do not silently replace them.
- Mark every check as NOT RUN, PASS, FAIL, or BLOCKED. Never fabricate GPU results.
- Use fixed seeds, train/validation/test partitions, leakage checks, baseline comparisons, and confidence intervals where appropriate.
- No GPU-heavy runs on the local Mac. Prepare Colab, Kaggle and Lightning AI launchers; record environment, dataset hashes, model revisions and outputs.
- Never commit API tokens, credentials, private datasets, model checkpoints or personal medical records.
- Keep all changes on the audit branch until reviewed.

## Individual audits

### 01 Financial sentiment distillation
Current evidence: 453-sentence Financial PhraseBank split; likely overlap with FinBERT's original training, so 97.57% baseline and 96.91% student accuracy cannot establish out-of-sample generalization.
Tasks: reproduce pruning and distillation deterministically; document exact model and dataset revisions; obtain genuinely independent financial sentiment test data with no training overlap; compare unpruned FinBERT, pruned-only, layer-dropped and distilled students. Report macro-F1, accuracy, classwise F1, parameter count, latency and memory; bootstrap paired uncertainty. GPU: optional for distillation, prepare hosted training.

### 02 Enterprise NL2SQL
Current evidence: prompt reduction around 63% on five demonstrations; no credible broad execution benchmark.
Tasks: construct a frozen held-out question set spanning joins, aggregation, filters, ambiguity, invalid requests and SQL injection attempts. Use SQLite or a safe isolated DB with read-only execution, parameterization and query timeouts. Compare full-schema prompting, table selection, and schema retrieval. Report execution accuracy, table recall, token usage, latency, cost and unsafe-query rejection. CPU/API: possible; no heavy GPU needed.

### 03 Bank customer risk engine
Current evidence: 500 synthetic customers, rule-derived targets and no raw-feature baseline.
Tasks: split before any fit or embedding normalization; compare majority/rule, logistic regression, XGBoost on raw numerical/categorical fields, embedding-only, and concatenated models. Report AUROC/PR-AUC, calibration, Brier score, regression MAE and uncertainty. Add label-leakage audit and separate non-rule-based evaluation if available. Do not claim production creditworthiness or fairness from synthetic labels. CPU only.

### 04 LLM data analyst agent
Current evidence: implementation demonstration; no frozen task-level benchmark established.
Tasks: audit arbitrary Python execution and sandbox it; disable unsafe tools by default. Build held-out tasks for descriptive stats, joins, plots and time-series prediction with known answers. Compare direct pandas scripts, non-agent tool calling and agent. Report exact/numeric correctness, chart validity, tool-call count, cost, latency and failure rate. Add prompt-injection tests. CPU/API.

### 05 Medical RAG assistant
Current evidence: retrieval/agent prototype, no validated clinical safety performance.
Tasks: partition MedQuAD at source/question-family level; compare no-retrieval LLM, BM25, dense-only and hybrid RAG with fixed generation settings. Measure retrieval recall@k, nDCG@k, supported-claim precision, abstention and citation correctness. Add adversarial/out-of-scope cases and disclaimers; do not present it as clinical decision support. Embedding generation can run hosted.

### 06 LangSmith LLM evaluation
Current evidence: only three saved CNN/DailyMail examples and external experiment links, no locally reproducible numeric ranking.
Tasks: export immutable prediction and score records; freeze a larger held-out test sample with article-level deduplication. Compare lead-3, T5-base, fine-tuned T5 and API model using ROUGE-1/2/L, semantic similarity, factual consistency and latency/cost. Report uncertainty and human-reviewed error cases. GPU optional for T5 inference; host if needed.

### 07 LoRA / QLoRA fine-tuning
Current evidence: PEFT demonstrations, not yet a comparable held-out benchmark.
Tasks: pin base-model revisions and license/access requirements; verify no evaluation examples appear in fine-tuning data. Compare frozen base, LoRA and QLoRA with matched prompts/data/budgets, plus full fine-tuning only if practical. Report task metrics, trainable parameters, peak VRAM, throughput and reproducibility. GPU required; launch on Kaggle/Colab/Lightning with runtime-specific dependency constraints. Do not assume bitsandbytes CUDA QLoRA works on Apple MPS.

### 08 Diffusion LoRA product images
Current evidence: SDXL LoRA training pipeline implemented but no real-data run recorded.
Tasks: validate image rights, duplicates, caption provenance and held-out product identities. Fix data-loading and training dry-run failures before scheduling GPU. Compare frozen SDXL vs LoRA at matched prompts/seeds, CLIP alignment and qualitative blinded review; report identity memorization and artifact failure cases. GPU required; use hosted platform, with checkpoint resume and quotas.

### 09 Product image segmentation
Current evidence: missing src.data import prevents FastAPI import; U²-Net and MODNet wrappers are stubs; no recorded evaluation.
Tasks: first repair imports and add FastAPI /health and /segment smoke tests. Either implement and test U²-Net and MODNet with pinned weights or explicitly mark unavailable rather than advertise functioning support. Add no-GPU dummy-model tests, RGBA/mask shape and padding round-trip tests, error handling, and deterministic sample fixtures. Compare threshold/GrabCut baseline, BiRefNet and any completed models on product-disjoint held-out images using IoU, Dice, boundary F1, alpha MAD, throughput and memory. GPU for real inference benchmarks; CPU for import and unit tests.

## Shared experiment contract
Each project should include:
1. AUDIT.md: claims, evidence links, status, limitations, exact commands.
2. requirements/lockfile and reproducible environment setup.
3. tests for import, data schema, leakage, evaluation and output artifacts.
4. configs for deterministic baselines and held-out splits.
5. results/README.md distinguishing NOT RUN from completed experiments.
6. scripts/launch_colab.py or notebook, Kaggle kernel specification, and Lightning AI launch instructions only where GPU is warranted.
7. CI that runs cheap smoke tests and never downloads multi-GB weights or launches paid jobs.

## Priority and acceptance gates
P0: project 09 import failure; secret scanning; project 04 tool-execution safety; project 05 medical framing.
P1: project 01 leakage-aware external test; project 03 raw-feature baselines; project 02 execution-based evaluation; project 06 reproducible scores.
P2: project 07/08 hosted training, and model benchmarks for 09.

A project is AUDITED only when its code and claims have been inspected individually. It is FIXED only when changes are committed and tests pass. It is VALIDATED only when frozen held-out metrics and provenance are recorded. It is GPU-READY only when a hosted smoke run succeeds; a launcher alone is PREPARED, not GPU-READY.

## Status update — 2026-10-15 (implementation audit)

**Branch:** `audit/nine-projects-2026-10`. All nine have received code-level audit remediation. The lightweight CPU audit workflow passed at commit `9a14e634` (run 38797696670). This is **not** an end-to-end validation of all projects. No GPU runs or independent real-data held-out scores were produced in this audit.

| Project | Implemented and checked by lightweight CI | Still required for VALIDATED status |
|---|---|---|
| 01 Financial sentiment | External held-out comparison/scoring and regression tests | Truly independent financial data, overlap audit, matched models and confidence intervals |
| 02 NL2SQL | Read-only SQLite evaluation harness and query-safety tests | Frozen real SQL question set, execution accuracy and unsafe-query evaluation |
| 03 Customer risk | Customer-disjoint raw-feature baselines and leakage checks | Non-rule-derived evaluation, calibration and external validity |
| 04 Data analyst agent | Non-executing baseline CLI, tests, and notebook explicit opt-in gate with static syntax regression | Isolate legacy arbitrary-code agent; benchmark realistic held-out tasks and injection defenses |
| 05 Medical RAG | BM25 retrieval baseline, recall/nDCG evaluation CLI and tests | Source-disjoint clinical QA evaluation, grounding and safety assessment |
| 06 LLM evaluation | Lead-3 baseline, ROUGE metrics, JSONL evaluation and tests | Larger frozen article-disjoint sample and actual model predictions |
| 07 LoRA/QLoRA | Group-disjoint held-out split/scoring CLI, tests, hosted GPU runbook | Implement/verify remote training jobs, run matched-base experiments, collect results |
| 08 Diffusion LoRA | Product-disjoint CSV splitter, manifest and CLI regression tests | Resolve training metadata contract, real licensed images, cloud smoke and quality evaluation |
| 09 Segmentation | I/O and API repairs, simple masks/baselines, mocked API tests added | Run full API suite in dependency-equipped CI; complete missing model wrappers and real-image benchmark |

**Scope caveat:** Project 09's `tests/test_api.py` is **not included** in the lightweight audit CI and is not independently verified by its green result. Likewise, GPU training scripts have not passed a cloud smoke run. The original experimental claims remain preliminary, not independently reproduced.

**GPU handoff:** `docs/audits/GPU_JOBS_FOR_CLAUDE_CODE.md` and `docs/audits/gpu_jobs.json` inventory jobs, blockers and suggested remote execution. PREPARED does not mean runnable or GPU-READY.

**Release gate:** Do not merge solely because CPU CI is green. Run Project 09 API tests with full dependencies, resolve Project 08 training-input mismatch, perform a manual security review of Project 04, and record dataset provenance plus real held-out results. Preserve unverified claims as such.
