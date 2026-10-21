# Audit continuation: 2026-10-21

Starting remote audit head: `c3cc3047addd397fb2e21a6726d1ad3c5b1b5aed`.
PR #1 was open and draft, 94 commits ahead of main, with 113 changed files;
all four head CI checks passed. The PR description still referred to `41abe5f`
and said no GPU job had run, although later commits and PR comments recorded FIN-01.

## Evidence checked

The FIN-01 full-run record reports an approved Kaggle T4 run at `2fbda19`,
258 seconds and 0.07 GPU-hours. The committed confusion matrices independently
reproduce every model's reported accuracy and macro-F1 for both splits (453
PhraseBank examples, 2,388 external tweets). Original per-example predictions
and private Kaggle artifacts were not downloaded during this continuation.
The single-seed result and its uncertainty remain as recorded in
[FIN01_RESULTS_2026-10-20.md](FIN01_RESULTS_2026-10-20.md); no new experiment ran.

## Changes

- M10: correct `pruning_results.json` to 9 remaining layers. Notebook 02 now
  serializes the saved model's configuration instead of `N_DROP`. A regression
  test executes the actual export expression without loading a model.
- Validate FIN-01 analysis inputs: duplicate/blank IDs, duplicate headers,
  absent model columns, unequal paired arrays, missing prediction files and
  nonpositive bootstrap counts now fail. Outputs cannot overwrite prediction
  CSVs or the run report.
- Update the GPU handoff and readiness checklist to reflect the recorded run.
- Refresh PR #1's description after pushing and checking the new CI runs.

## Local validation

Python 3.11 project-specific uv environment, synced offline from the existing
CPU lockfile (58 packages; 415 MB). No dependency pins changed.

- FIN-01 tests: 22 passed.
- Full CPU regression command: 257 passed, 1 skipped, exit 0.
- Mocked segmentation API: 15 passed, exit 0.
- Ruff syntax/undefined-name gate and `git diff --check`: clean.

The skipped SDXL smoke test needs the optional torch environment. Four existing
notebook missing-ID warnings and the Starlette/httpx deprecation remain; a local
joblib CPU-core probe warning also occurred in the sandbox. No model downloads,
API inference, training, shared-cache cleanup or merge was performed.

## Next decisions

The most useful next FIN-01 experiment remains a matched KD-versus-cross-entropy
ablation across several seeds. This changes the experimental protocol and uses
GPU resources, so it requires explicit approval before preparation/execution.
Other outstanding blockers remain in [ISSUES_2026-10-20.md](ISSUES_2026-10-20.md).
