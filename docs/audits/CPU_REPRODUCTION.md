# Reproducing the CPU results

All commands run from the repository root unless a `cd` is shown. No GPU, no model training.
Commands that regenerate committed files write to a fresh temporary directory, `OUT=$(mktemp -d)`
(set it once per shell), so committed data and results are never overwritten; compare the new
file with the committed one afterwards (for example with `cmp`).

## Test suites (no network)

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python \
  -r .github/workflows/audit-cpu-requirements.lock.txt
export PATH="$PWD/.venv/bin:$PATH"
ruff check --isolated --select E9,F63,F7,F82 .
PYTHONPATH=09-product-image-segmentation python -m pytest -rfEs \
  tests 0[1-8]-*/tests \
  09-product-image-segmentation/tests/test_data_io.py 09-product-image-segmentation/tests/test_baselines.py \
  09-product-image-segmentation/tests/test_metrics.py 09-product-image-segmentation/tests/test_pipeline.py \
  09-product-image-segmentation/tests/test_protocol.py 09-product-image-segmentation/tests/test_heldout_inputs.py
(cd 09-product-image-segmentation && PYTHONPATH=. python -m pytest -rfEs tests/test_api.py)
```

Opt-in smoke tests that need the training stack (`torch`, `transformers`, `peft`, `diffusers`,
`accelerate`, `torchvision`) and a local CLIP tokenizer directory:

```bash
TINY_SDXL_TOKENIZER_DIR=<dir with vocab.json, merges.txt> ACCELERATE_USE_CPU=true \
  python -m pytest 08-diffusion-lora-product-images/tests/test_train_smoke.py
```

## Project 06: offline checks and the completed cached-T5 comparison

Project 06 uses its own uv lockfile (`06-llm-evaluation-langsmith/uv.lock`). `D` is the pinned
CNN/DM 3.0.0 snapshot (`abisee/cnn_dailymail@96df5e6`); outputs go to a fresh `OUT=$(mktemp -d)`
and are compared with the committed files.

| Check | Command | Inputs |
|---|---|---|
| 06 project tests (project uv lockfile; no model, network or GPU) | `cd 06-llm-evaluation-langsmith && uv sync --frozen && uv run --frozen pytest -q tests` | committed (synthetic data) |
| 06 split overlap, full test and frozen sample | `cd 06-llm-evaluation-langsmith && uv run --frozen python scripts/cnndm_split_overlap.py --test $D/test-00000-of-00001.parquet --validation $D/validation-00000-of-00001.parquet --train $D/train-0000{0,1,2}-of-00003.parquet --sample-ids results/cnndm_test_sample_seed0_n500.ids.txt --output "$OUT/cnndm_split_overlap_v2.json"` (compare with `results/`) | test, validation and train parquet at `96df5e6` (train ~772 MB; download needs approval if not cached) |
| 06 completed cached-T5 evidence verification (no dependencies or model) | `cd 06-llm-evaluation-langsmith && python scripts/verify_cpu_t5_results.py` | committed text-free metrics, protocol and manifest; full generation/re-score commands in the measured report |

The eight-article CPU smoke results in the session notes are not evidence.

## Measured results

| Result | Command | Inputs |
|---|---|---|
| 01 external FinBERT | `cd 01-financial-sentiment-distillation && python scripts/predict_sentiment.py --csv sent_valid.csv --label-map twitter-fin --model ProsusAI/finbert --model-revision 4556d13015211d73dccd3fdd39d39232506f3e43 --output outputs/tw.csv && python external_holdout_eval.py --csv outputs/tw.csv --training-texts <phrasebank sentences> --output outputs/tw_eval.json` | `bash gpu_jobs/fetch_data.sh FIN-01 data` (Linux; use `shasum -a 256` on macOS) |
| 01 project tests (project uv lockfile) | `cd 01-financial-sentiment-distillation && uv sync --locked --group dev && HF_HUB_OFFLINE=1 uv run --locked --group dev pytest -q tests` | committed |
| 01 KD/CE scores and paired-seed intervals (no model) | `cd 01-financial-sentiment-distillation && uv run --locked python scripts/verify_ablation.py --summary results/kd_vs_ce_2026-10-22/ablation_summary.json --predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz` | committed |
| 01 teacher CPU vs committed T4 predictions, fp32 and dynamic int8 | `cd 01-financial-sentiment-distillation && HF_HUB_OFFLINE=1 uv run --locked python scripts/cpu_benchmark.py --phrasebank-zip data/FinancialPhraseBank-v1.0.zip --external-csv data/sent_valid.csv --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz --variants fp32 int8-dynamic --threads 2 --skip-latency --output outputs/teacher_cpu.json` | `fetch_data.sh FIN-01 data`; cached `ProsusAI/finbert@4556d13` (~418 MB); student commands need approved downloads, see `01-.../notes/SESSION_2026-10-24_CPU_INFERENCE.md` §5 |
| 02 gold set integrity | `cd 02-enterprise-nl2sql && python execution_eval.py verify-gold --db notebooks/chinook.db --questions data/chinook_heldout_v1.jsonl --output outputs/gold.json` | committed |
| 02 project tests (project uv lockfile) | `cd 02-enterprise-nl2sql && uv sync --locked && uv run --locked pytest -q` | committed |
| 02 re-score stored local-model replies (no inference) | `cd 02-enterprise-nl2sql && uv run --locked python reparse_predictions.py --input results/heldout_predictions_v1.jsonl --output outputs/heldout_v1_reparsed.jsonl && uv run --locked python execution_eval.py score --db notebooks/chinook.db --questions data/chinook_heldout_v1.jsonl --predictions outputs/heldout_v1_reparsed.jsonl --output outputs/heldout_v1_score.json` | committed (`results/`); generating new predictions needs local Ollama `llama3.2:latest` and is not part of CPU reproduction |
| 04 project tests (project uv lockfile) | `cd 04-data-analyst-agent && uv sync --locked --group dev && uv run --locked --group dev pytest -q tests` | committed; the frozen-answer test skips until datasets are fetched |
| 04 datasets and frozen answers | `cd 04-data-analyst-agent && uv run --locked python fetch_data.py && uv run --locked python tasks/independent_check.py --verify` | network once (SHA-256 pinned); `--from-dir` imports verified copies |
| 04 safe baseline, post-review (held-out already inspected) | `cd 04-data-analyst-agent && uv run --locked python evaluate.py --split heldout --layer operation --output /tmp/p04/heldout_operation.json && uv run --locked python evaluate.py --split heldout --layer nl --parser rules --output /tmp/p04/heldout_nl_rules.json` | compare with `results/post_review/`; the evaluator refuses to overwrite existing files. Historical 44/45 (parser `83aeae7`): see the project's session notes |
| 03 project tests (project uv lockfile) | `cd 03-bank-customer-risk-engine && uv sync --locked && OMP_NUM_THREADS=2 nice -n 10 uv run --locked pytest -q tests` | committed |
| 03 synthetic data and raw baselines | `cd 03-bank-customer-risk-engine && uv run --locked python scripts/make_synthetic_dataset.py --output "$OUT/synthetic_pairs.csv" && cmp "$OUT/synthetic_pairs.csv" data/synthetic_pairs_v1.csv && uv run --locked python raw_feature_baseline.py --csv data/synthetic_pairs_v1.csv --exclude default_prob adj_rate client_idx txn_idx transaction_id product_id --cv-repeats 10 --bootstrap 1000 --output "$OUT/raw_baseline_grouped_cv.json"` (compare with `results/raw_baseline_grouped_cv_v2.json`) | committed |
| 03 separate real default-risk task | `cd 03-bank-customer-risk-engine && uv sync --locked --extra data && OMP_NUM_THREADS=2 nice -n 10 uv run --locked python scripts/real_credit_eval.py --dataset taiwan --source D/taiwan.zip --manifest splits/taiwan_split_v1.json --output "$OUT/real_taiwan_default.json"`; repeat with `--drop-protected` and with `--dataset south_german --source D/south_german.zip --manifest splits/south_german_split_v1.json` (about 2.5 min in total; the script verifies source hashes, loads the frozen splits and refuses existing or aliased outputs) | UCI zips 350 and 522 (pinned URLs and SHA-256 in `03-.../REVIEW_NOTES_2026-10.md`, section 6); not committed |
| 05 project tests (project uv lockfile, no torch) | `cd 05-medical-rag-assistant && uv run --locked --offline pytest -q -p no:cacheprovider tests` | committed; the default `dev` group installs numpy and pytest only |
| 05 BM25, historical corpus v1 | `cd 05-medical-rag-assistant && uv run --locked python scripts/run_liveqa_eval.py --medquad D/MedQuAD --liveqa D/LiveQA_MedicalTask_TREC2017 --qrels-dir D/liveqa_qrels --corpus-version v1 --conflict-policy max --output "$OUT/liveqa_bm25_v1_conflict_max.json"` (compare with `results/`: ids and counts exact, floats to about 1e-15) | `fetch_data.sh MED-05 D` |
| 05 dense / hybrid, historical corpus v1 | `cd 05-medical-rag-assistant && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" uv run --locked --group dense python scripts/dense_liveqa_eval.py` with the same data arguments, `--corpus-version v1 --model-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and `--output "$OUT/liveqa_dense_minilm_v1_conflict_max.json"` (about 3 min on an idle CPU) | as above + `all-MiniLM-L6-v2@1110a24`; revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` has identical config, tokenizer and `model.safetensors` (LFS `53aa5117…`) and may be passed instead when only it is cached (used for the 2026-10-24 reproduction) |
| 05 BM25, corpus v2 (ID-collision fix) | the BM25 command with `--corpus-version v2` and `--output "$OUT/liveqa_bm25_v2_conflict_max.json"` | compare with `results/liveqa_bm25_v2_conflict_{max,min}.json`; LiveQA dense/hybrid were not regenerated on v2 |
| 05 paired differences (no data) | `cd 05-medical-rag-assistant && uv run --locked python scripts/paired_differences.py --policy max` (prints only) | committed per-query scores |
| 06 Lead-3 | `cd 06-llm-evaluation-langsmith && python scripts/cnndm_lead3_baseline.py --test test.parquet --validation validation.parquet --output "$OUT/cnndm_lead3_test_v1.json"` (≈75 s; compare with `results/`) | CNN/DM 3.0.0 test/validation parquet at `96df5e6` |

Repeat the 05 commands with `--conflict-policy min` (and `_min` output names) for the strict-label variant.
Project 05 notes: `run_liveqa_eval.py`, `dense_liveqa_eval.py`, `paired_differences.py --output`
and `run_retrieval_baseline.py` replace an existing file at `--output`, so keep them on `$OUT`
and never pass a path under `results/`. Without `--corpus-version v1` these scripts use corpus v2
and do not reproduce the historical v1 files. The MedQuAD development runs and the LiveQA
re-ranking run use guarded runners that refuse existing or aliased outputs; the LiveQA re-ranking
run (v3) is PENDING owner approval and is not part of CPU reproduction (procedure in
`05-medical-rag-assistant/notes/INTEGRATION_HANDOFF.md`).

## Project 08/09 continuation (offline)

The root suite collects Project 08 synthetic data/guard tests and Project 09 verified-input/protocol tests. The SDXL smoke is opt-in and is not part of this continuation. Run Project 09 with its existing project-local locked environment for the stand-in BiRefNet tests (torch); no weights are loaded. Do not regenerate committed segmentation baselines or run BiRefNet as a test. Its compute approval is pending.
