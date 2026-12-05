# Session notes: project 06 (review/project-06)

Internal working notes for the parallel-session audit. Not part of the public README.

2026-10-26 continuation: the approved two-cached-T5, 500-article CPU experiment
completed. Its existing outputs were recovered, independently re-scored and
verified without repeating generation. See
[the measured report](notes/SUM06_CPU_T5_RESULTS_2026-10-26.md).
Pending-run instructions below describe the earlier preparation state; FLAN-T5,
downloads and hosted GPU remain pending, but the two-model CPU comparison does not.

Base: `origin/audit/nine-projects-2026-10` at `d251f7e`. Worktree:
`~/Documents/GitHub/ai-portfolio-sessions/project-06`.

## Goal

Compare local open-weight summarizers against Lead-3 on CNN/DailyMail without paid
APIs. Preserved baseline (2026-10-20, full test, n = 11,490, stemmed `rouge-score`):
Lead-3 ROUGE-1/2/Lsum 39.91 / 17.38 / 36.20.

## Environment

`uv sync --extra generate` in this directory (Python 3.12, torch 2.14.1 CPU,
transformers 5.19.0, rouge-score 0.1.2; `pyproject.toml` + `uv.lock`). `.venv` is
about 888 MB, mostly torch, cloned from the shared uv cache. Scoring alone needs only
`uv sync` (no torch).

## Cached inputs (read-only, shared HF cache)

| Item | State | Use |
|---|---|---|
| `abisee/cnn_dailymail` @ `96df5e6` test, validation, train x3 | complete, SHA-256 verified | sample, Lead-3, overlap |
| `t5-base` @ `a9723ea` | complete (safetensors 892 MB) | `t5_base` |
| `flax-community/t5-base-cnn-dm` @ `ca9588f` | complete (safetensors 892 MB) | `t5_cnndm` |
| `google/flan-t5-base` | not cached | needs ~990 MB download: **approval required** |
| `google/pegasus-cnn_dailymail` | config/tokenizer only, no weights | weights ~2.3 GB: **approval required** |
| `sshleifer/distilbart-cnn-12-6` | config only | weights ~1.2 GB: **approval required** |

The train split was already cached, so the 772 MB train-overlap check ran without a
download.

Licenses (model cards, checked 2026-10-24): `t5-base` Apache-2.0;
`flax-community/t5-base-cnn-dm` Apache-2.0 (base `t5-base-openwebtext`, CNN/DM split
unstated). Dataset card: Apache-2.0, but article text remains CNN/Daily Mail
copyright, so predictions JSONL (which embeds articles) stays in `outputs/` and is
gitignored.

## Evidence produced this session

1. **Train/validation/test overlap**: measured, `results/cnndm_split_overlap_v1.json`.
   Test vs train: 0 exact articles, 0 shared ids, 1 first-60-token near duplicate,
   6 identical highlights. v1's sample field merged categories and omitted reference
   summaries; see the review fixes below and `cnndm_split_overlap_v2.json`.
2. **Frozen sample**: `results/cnndm_test_sample_seed0_n500.ids.txt` (ids only).
   It is the same ordering `generate_summaries.py --n 500 --seed 0` already produced,
   so `--n 8` smoke runs are its first 8 articles.
3. **CPU smoke, n = 8: SMOKE ONLY, NOT evidence; no model ranking may be drawn from it.** 2 threads, load average
   ~26 on 11 cores from other sessions. Identical decoding for both models.

   | n = 8 smoke | R-1 | R-2 | R-Lsum | mean words | truncated | cap hits | failures |
   |---|---|---|---|---|---|---|---|
   | Lead-3 | 39.64 | 15.05 | 36.63 | 72.0 | n/a | n/a | n/a |
   | t5_base | 40.21 | 14.43 | 38.82 | 50.0 | 7/8 | 0 | 0 |
   | t5_cnndm | 41.47 | 14.66 | 38.97 | 60.1 | 7/8 | 0 | 0 |

   Paired t5_base minus t5_cnndm intervals all span 0 (e.g. R-1 [-6.7, +4.6]).
   Wall time: t5_base 1,370 s (includes warm-up under heavy load), t5_cnndm 139 s.
   7 of 8 articles exceed 512 input tokens (mean untruncated 914), so truncation
   will be common. It must be reported, and Lead-3 is not affected by it.

## Code changes

- `scripts/generate_summaries.py`: `--ids` (frozen list), `--write-ids`, `--limit`,
  explicit `--length-penalty` / `--min-new-tokens` so checkpoint `task_specific_params`
  never differ silently, `--threads`, `--local-files-only`; per-article `generation`
  metadata (input tokens, truncated, output tokens to EOS, cap hit, error); failures
  become empty predictions and are counted; manifest records environment and counts.
- `scripts/score_predictions.py`: `--status` label, mean summary words, generation
  summary per model, paired differences between every pair of models.
- `scripts/cnndm_split_overlap.py`: new, no downloads.
- Tests at `92c3d63`: 3 new (16 project tests pass; root `test_gpu_jobs.py` 12 pass;
  `test_notebook_integrity.py` 43 pass with `uv run --with nbformat`). At `d47c09e`:
  39 project tests pass (see the handoff below for the current counts).

## Review fixes (2026-10-25)

Three review findings, each fixed with synthetic offline regression tests in
`tests/test_review_fixes.py` (20 tests; all 20 fail or error against the previous
scripts, all pass now):

1. **Overlap categories.** v1 merged article, prefix and id matches into one sample
   list and never checked reference summaries for the sample. The script now reports
   `article_exact`, `article_first_60_tokens`, `id` and `reference_summary_exact`
   separately (counts and ids) for the full test split and the frozen sample, and
   rejects unknown or repeated sample ids. New evidence:
   `results/cnndm_split_overlap_v2.json` (same parquet hashes, full-test counts equal to
   v1). Sample: 0 measured overlaps in all four categories vs train and vs validation. v1 is
   kept unchanged. This only rules out these four kinds of CNN/DM split overlap; it does
   not establish that the models' pretraining or fine-tuning data excluded these test
   articles (see Limitations).
2. **Id integrity and coverage.** Generation rejects duplicate source ids instead of
   silently dropping them. Scoring rejects duplicate prediction ids, and with
   `--ids [--limit N]` requires exact coverage of the frozen ids (missing and unexpected
   ids both fail). The report gets a `coverage` block with the frozen-id hash.
3. **Checkpoints and resume.** Per-model `<output>.checkpoints/<name>.jsonl`, appended,
   flushed and fsynced after each batch, plus `<name>.config.json` recording model id,
   requested and resolved revision (cache snapshot SHA), decoding settings, batch size,
   test SHA-256, id-list SHA-256 and per-session environment. `--resume` refuses any
   config difference, an unverifiable revision, a missing config, corrupt or duplicate
   or out-of-order rows; it discards only a torn final line. Without `--resume` an
   existing checkpoint is never overwritten. A model that is already complete is not
   reloaded.

Follow-up (2026-10-25): the checkpoint config also stores `prompt_template_sha256`
(SHA-256 of the template text, not only its `--prompt` name), so editing a template
blocks resume. Config writes, the validated-prefix rewrite, `--write-ids`, the output
JSONL and the manifest use `atomic_write` (temporary sibling, flush, fsync, `os.replace`,
directory fsync). A failure before `os.replace` preserves the old file and removes the
temporary one. If the directory fsync fails after `os.replace`, the new file is already
installed and the error is raised; there is no rollback, and whether the rename survives
a system crash is uncertain. Tests cover only failures before `os.replace`. Per-batch appends stay
append-plus-fsync with torn-line recovery. 4 more tests (changed template; interrupted
rename of the checkpoint and of its config, each leaving the original bytes and no
temporary files and still resumable; failed fsync keeps the old file). All 4 fail
against the previous generator. Checkpoints written before this change lack the
prompt hash and will be refused on resume (none exist from real runs).

No inference was run for these fixes. The n = 8 smoke predictions predate the
checkpoint format and are not reused.

## PENDING runs (exact commands; none authorized yet)

Status: the 500-article comparison is **PENDING separate owner approval**. No model
result beyond the n = 8 smoke exists.

### Pre-execution checks (required; stop if any fails)

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-06/06-llm-evaluation-langsmith
git status --short                      # clean tree on review/project-06
df -h ~                                 # need >= 5 GB free (outputs are a few MB; margin for venv/cache)
memory_pressure | tail -1               # free percentage should be >= 25%
uptime                                  # prefer load average below the core count (11)
sysctl -n hw.memsize                    # 19.3 GB total; estimate (not measured) ~1-2 GB per fp32 T5-base with 4 beams
H=~/.cache/huggingface/hub
ls $H/models--t5-base/snapshots/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1/model.safetensors
ls $H/models--flax-community--t5-base-cnn-dm/snapshots/ca9588f84b0269a7ba9267ebf6f5a4438e459d6e/model.safetensors
shasum -a 256 $H/datasets--abisee--cnn_dailymail/snapshots/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/test-00000-of-00001.parquet
# expect 04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e
uv sync --frozen --extra generate       # project lockfile only; no upgrades
```

If disk, memory or load is insufficient, leave the run PENDING.

### A. CPU generation with cached models (needs owner approval)

Models load one at a time; 4 threads keeps the run polite on the shared machine.
Expect hours (the smoke run took 139 to 1,370 s for 8 articles per model at 2
threads under heavy load).

```bash
D=~/.cache/huggingface/hub/datasets--abisee--cnn_dailymail/snapshots/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
uv run --frozen --extra generate python scripts/generate_summaries.py \
  --test $D/test-00000-of-00001.parquet --ids results/cnndm_test_sample_seed0_n500.ids.txt \
  --local-files-only --threads 4 --batch-size 4 \
  --model t5_base=t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
  --model t5_cnndm=flax-community/t5-base-cnn-dm@ca9588f84b0269a7ba9267ebf6f5a4438e459d6e \
  --output outputs/cnndm_test500/predictions.jsonl
```

Resume after an interruption: the identical command plus `--resume`. Any change to
ids, models, revisions, decoding, prompt template or batch size is refused.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
uv run --frozen --extra generate python scripts/generate_summaries.py \
  --test $D/test-00000-of-00001.parquet --ids results/cnndm_test_sample_seed0_n500.ids.txt \
  --local-files-only --threads 4 --batch-size 4 \
  --model t5_base=t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
  --model t5_cnndm=flax-community/t5-base-cnn-dm@ca9588f84b0269a7ba9267ebf6f5a4438e459d6e \
  --output outputs/cnndm_test500/predictions.jsonl --resume
```

Scoring (no torch needed; checks exact coverage of the 500 frozen ids):

```bash
uv run --frozen python scripts/score_predictions.py --input outputs/cnndm_test500/predictions.jsonl \
  --ids results/cnndm_test_sample_seed0_n500.ids.txt --output results/cnndm_test500_scores_v1.json
```

Commit only `results/cnndm_test500_scores_v1.json` and the manifest
(`outputs/cnndm_test500/predictions.manifest.json`, copied to `results/`); the
predictions JSONL embeds article text and stays untracked.

B. Needs **download approval** (~990 MB): add
   `--model flan_t5_base=google/flan-t5-base@<pinned sha>` to A. Pin the revision first.
   Optional CNN/DM-tuned references (approval, 1.2 to 2.3 GB): `sshleifer/distilbart-cnn-12-6`,
   `google/pegasus-cnn_dailymail`. These use different tokenizers, so a 512-token budget
   is not the same amount of article text. Report truncation per model or switch to a
   word-level budget (a methodological choice: ask first).

C. Hosted GPU alternative: `gpu_jobs/run_job.sh SUM-06` (approval required, even on
   free quota).

## Proposed shared-infrastructure patch (for the integration session; not applied)

`gpu_jobs/run_job.sh`, SUM-06 block: use the frozen id list and pinned revisions so
hosted and local runs score the same articles with the same weights:

```diff
-    n=500; smoke && n=8
-    python scripts/generate_summaries.py --test "$DATA/cnndm_test.parquet" --n "$n" \
-      --model t5_base=t5-base --model flan_t5_base=google/flan-t5-base \
-      --model t5_cnndm=flax-community/t5-base-cnn-dm --output "$RUN_DIR/predictions.jsonl"
+    limit=""; smoke && limit="--limit 8"
+    python scripts/generate_summaries.py --test "$DATA/cnndm_test.parquet" \
+      --ids results/cnndm_test_sample_seed0_n500.ids.txt $limit \
+      --model t5_base=t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
+      --model flan_t5_base=google/flan-t5-base \
+      --model t5_cnndm=flax-community/t5-base-cnn-dm@ca9588f84b0269a7ba9267ebf6f5a4438e459d6e \
+      --output "$RUN_DIR/predictions.jsonl"
+    python scripts/score_predictions.py --input "$RUN_DIR/predictions.jsonl" \
+      --ids results/cnndm_test_sample_seed0_n500.ids.txt $limit --output "$RUN_DIR/scores.json" ;;
```

(The existing `score_predictions.py` line in that block is replaced by the last two
lines. Add `--resume` to the generation command when re-launching an interrupted job.)

`docs/audits/GPU_JOBS_FOR_CLAUDE_CODE.md` SUM-06 says to score with `offline_eval.py`.
It should point to `scripts/score_predictions.py` (stemmed ROUGE-Lsum, paired CIs), and
`offline_eval.py` should stay an unstemmed LCS cross-check.

`docs/audits/NINE_PROJECT_AUDIT_2026-10-15.md`, project 06 row: under the audit's own
definitions the project is FIXED (code committed, tests pass) but not VALIDATED (no
frozen held-out model metrics yet). Suggested "Still needed" text: "Approved 500-article
cached-model CPU run (or hosted SUM-06), then scores with paired Lead-3 differences".

## Limitations

- ROUGE is lexical overlap only. Factual consistency, semantic similarity and human
  error review (requested in the 2026-10-15 audit) are not done.
- The T5 pair does not isolate a clean fine-tuning effect: `t5_cnndm` descends from
  `flax-community/t5-base-openwebtext`, not from `t5-base`, so any difference mixes
  lineage, pretraining data and CNN/DM fine-tuning.
- Zero measured split overlap for the frozen sample does not establish absence of
  pretraining or fine-tuning contamination: `t5-base` may have seen CNN/DM in T5's
  multi-task mixture, and the `t5_cnndm` card does not state its training split.
- `t5-base` CNN/DM exposure is uncertain (see README provenance table).
- n = 500 is a sample of the 11,490-article test set, so its Lead-3 will differ
  slightly from the full-test baseline. Paired differences use the same 500 articles.

## Integration handoff (prepared 2026-10-25)

- Branch `review/project-06`, base `d251f7e` (`origin/audit/nine-projects-2026-10`).
  Reviewed HEAD before this note: `d47c09ebff179e8bbb029eed835edc57df637a05`; one
  documentation-only commit follows it (atomic-write wording, run commands, checks).
- Cherry-pick order (oldest first; all touch only `06-llm-evaluation-langsmith/`):
  `0bb87e4`, `606e0a1`, `7364665`, `92c3d63`, `6fe0a91`, `915a535`, `6212bcb`,
  `d47c09e`, then the documentation commit after it.
- Evidence (SHA-256): `results/cnndm_lead3_test_v1.json` f02f956f...(unchanged since
  `d251f7e`); `results/cnndm_split_overlap_v1.json` 9c3d2338...;
  `results/cnndm_split_overlap_v2.json` 03cca599...;
  `results/cnndm_test_sample_seed0_n500.ids.txt` b2ac918d... (500 ids); `uv.lock` 5a32387f....
- Lint (first run at handoff, ruff 0.16.7 and pyflakes from the base Anaconda install,
  not installed by this project): the only correctness finding (pyflakes / ruff F,E9) is
  `offline_eval.py:12` unused `import math`, pre-existing and in a file this branch does
  not change. Ruff's default style rules give 14 findings vs 9 on the base files; the 5
  added are 3 x BLE001 (deliberate broad `except` for per-article failure capture and
  cache lookup), 1 x TRY004 and 1 x RUF100. Not fixed (out of scope for a docs-only commit).
