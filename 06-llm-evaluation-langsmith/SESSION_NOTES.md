# Session notes: project 06 (review/project-06)

Internal working notes for the parallel-session audit. Not part of the public README.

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
3. **CPU smoke, n = 8: plumbing check only, NOT evidence.** 2 threads, load average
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
- Tests: 3 new (16 project tests pass; root `test_gpu_jobs.py` 12 pass;
  `test_notebook_integrity.py` 43 pass with `uv run --with nbformat`).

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
   v1). Sample: 0 in all four categories vs train and vs validation. v1 is kept unchanged.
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
directory fsync; the temporary file is removed on failure). Per-batch appends stay
append-plus-fsync with torn-line recovery. 4 more tests (changed template; interrupted
rename of the checkpoint and of its config, each leaving the original bytes and no
temporary files and still resumable; failed fsync keeps the old file). All 4 fail
against the previous generator. Checkpoints written before this change lack the
prompt hash and will be refused on resume (none exist from real runs).

No inference was run for these fixes. The n = 8 smoke predictions predate the
checkpoint format and are not reused.

## PENDING runs (exact commands)

Run from this directory. `D` is the cached dataset snapshot:

```bash
D=~/.cache/huggingface/hub/datasets--abisee--cnn_dailymail/snapshots/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0
```

A. CPU, cached models only, no approval needed but slow on the shared machine
   (rough guess from the smoke run: hours at 2 threads under the current load).
   Start it when load is low:

```bash
HF_HUB_OFFLINE=1 uv run --frozen python scripts/generate_summaries.py \
  --test $D/test-00000-of-00001.parquet --ids results/cnndm_test_sample_seed0_n500.ids.txt \
  --local-files-only --threads 4 --batch-size 4 \
  --model t5_base=t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
  --model t5_cnndm=flax-community/t5-base-cnn-dm@ca9588f84b0269a7ba9267ebf6f5a4438e459d6e \
  --output outputs/cnndm_test500/predictions.jsonl
# after an interruption, rerun the same command with --resume appended
uv run --frozen python scripts/score_predictions.py --input outputs/cnndm_test500/predictions.jsonl \
  --ids results/cnndm_test_sample_seed0_n500.ids.txt --output results/cnndm_test500_scores_v1.json
```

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

## Limitations

- ROUGE is lexical overlap only. Factual consistency, semantic similarity and human
  error review (requested in the 2026-10-15 audit) are not done.
- The T5 pair does not isolate fine-tuning: different starting checkpoints.
- `t5-base` CNN/DM exposure is uncertain (see README provenance table).
- n = 500 is a sample of the 11,490-article test set, so its Lead-3 will differ
  slightly from the full-test baseline. Paired differences use the same 500 articles.
