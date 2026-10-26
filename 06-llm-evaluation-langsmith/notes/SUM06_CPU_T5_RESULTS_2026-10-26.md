# Cached-T5 CPU comparison on 500 CNN/DailyMail articles

## Measured result

The existing, completed run was recovered and independently verified on 2026-10-26.
No generation was repeated during recovery. Both checkpoints improve over Lead-3
on the frozen sample under the recorded ROUGE protocol. No clear difference between
the two T5 systems was detected; this does not establish equivalence.

Scores below are ROUGE F-measure multiplied by 100. Intervals are paired,
article-bootstrap percentile intervals, 1,000 draws, seed 0, as pre-registered.

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lsum minus Lead-3, 95% CI |
|---|---|---|---|---|
| Lead-3 | 40.13 | 17.29 | 36.33 | reference |
| T5-base | 41.43 | 19.11 | 38.45 | +2.12 [1.13, 3.13] |
| T5 CNN/DM | 41.39 | 18.77 | 38.40 | +2.07 [1.06, 3.09] |

T5-base minus T5 CNN/DM Lsum: +0.05 [-0.95, 1.06] points. The pre-registered
reverse comparison (CNN/DM minus base) is -0.05 [-1.06, 0.95]. Other paired
metrics and absolute intervals are in the score JSON. Intervals are pointwise,
not corrected for multiple comparisons, and condition on these checkpoints and
this protocol; they do not cover training or protocol-selection uncertainty.

## Protocol and execution provenance

- Published base: `21fd153fa24a4f223d16d223cde8ca12e058fffa`.
- Scorer enhancement: `e4d2487936501b7f7868461ad47c8db5f2f02f39`.
- Pre-registration committed before generation: `8fd247719ea4d3ac6b643b830e2ee086b63ef114`.
- Exact pinned models, dataset, commands, decoding and code hashes:
  `results/cnndm_test500_cpu_t5_protocol_v1.json`.
- Captured runtime provenance: `results/cnndm_test500_cpu_t5_manifest_v1.json`.
- Both systems used 4 beams, 512 input tokens, 128 maximum new tokens,
  length penalty 1, no-repeat trigram size 3, batch size 4 and 2 CPU threads.
- 500/500 unique frozen IDs in exact order; 1,000 generated predictions.
- Both models: zero failures, empty outputs or output-cap hits; 415/500 (83%)
  inputs truncated. Mean full input length: 983.366 tokens.
- Mean output length: 48.842 words (base), 52.86 (CNN/DM), versus 75.734 (Lead-3).
- Existing `/usr/bin/time -l` log: 3,026.32 seconds elapsed (50.44 minutes),
  2,194,178,048 bytes maximum RSS (2.04 GiB). These are observations on a shared
  machine, not controlled latency comparisons. Start/end: 2026-10-26
  20:20:23 to 21:11:00 Europe/Rome. No resume was needed in the recorded run.

## Verification and reproduction

The recovered raw JSONL was re-scored with `rouge-score==0.1.2`; every mean,
interval, paired difference and text-free per-article metric matched exactly.
The verifier checked all 500 articles/references against the pinned parquet and
both checkpoints against the combined predictions. Code and lockfile hashes
match pre-registration. Raw source/generated text remains gitignored in
`outputs/cnndm_test500_cpu_t5_v1/`; it is not committed.

Without any dependency, model or dataset:

```bash
python scripts/verify_cpu_t5_results.py
```

This recomputes aggregation, bootstrap intervals and provenance consistency from
the text-free artifact; it does not independently establish ROUGE extraction,
checkpoint byte identity, or source-data authenticity. Artifact hashes and the
separate raw-data verification scope are recorded in
`results/cnndm_test500_cpu_t5_verification_v1.json`.

With the existing raw outputs and project environment, re-score to new files:

```bash
OUT=$(mktemp -d)
uv run --locked --offline python scripts/score_predictions.py \
  --input outputs/cnndm_test500_cpu_t5_v1/predictions.jsonl \
  --ids results/cnndm_test_sample_seed0_n500.ids.txt \
  --output "$OUT/scores.json" --per-article "$OUT/per_article.json"
```

Full generation/resume commands are preserved in the pre-registration. Do not
rerun generation just to verify the committed numbers. Further experiments need
their own approval; FLAN-T5, downloads and hosted GPU remain pending.

## Scientific limits

- CNN/DM T5 descends from `t5-base-openwebtext`, not the compared `t5-base`.
  This comparison does not isolate a fine-tuning effect.
- CNN/DM exposure during pretraining/fine-tuning is unresolved. The measured
  four-way split-overlap check does not rule out checkpoint contamination.
- The first eight frozen articles were used previously for a smoke run; this
  is not an entirely previously unseen blind sample.
- Lead-3 sees the full article; model inputs are capped at 512 tokens. This is
  the recorded protocol, not a comparison of equal article coverage.
- ROUGE measures lexical overlap. Factual consistency, semantic similarity,
  human error review, grounding and production readiness are unverified.
- No model, decoding or sample tuning was performed after observing this run.

## Local integration handoff

Integrate the scorer change, pre-registration and recovery/evidence commit in
order onto a continuation branch, preserving older smoke and full-test Lead-3
evidence. Update shared status from pending to measured for the two cached T5
systems only. Do not label FLAN-T5 or hosted SUM-06 executed. No push is authorized
by this recovery step.
