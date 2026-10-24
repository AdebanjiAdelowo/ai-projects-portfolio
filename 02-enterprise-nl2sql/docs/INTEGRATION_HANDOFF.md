# Project 02 integration handoff

Branch `review/project-02`, base `d251f7e` (`origin/audit/nine-projects-2026-10`).
Independently reviewed HEAD: `bfbd2cad933294a0b086fff0e2601e688f069470`. The documentation
commit that adds this file follows it; it changes only `02-enterprise-nl2sql/docs/`.

## Commits since d251f7e (cherry-pick in this order)

| # | Commit | Summary |
|---|---|---|
| 1 | `eb65a54704e8499f58e6d2bbe01f6778ee028ff2` | Harden read-only guard; explicit-decline metric; project uv environment |
| 2 | `9db5df3ee3b27af1856a6168b9a492b0be167722` | Generator, dev set, pre-declared selection protocol (before any model output) |
| 3 | `d253293551ec069acda9d9f9b77062874040b482` | Freeze generation config v1 from dev selection (before held-out generation) |
| 4 | `7e4351dff14dc293bc1c5d3100fe87554861a3f9` | Held-out results for Llama 3.2 3B |
| 5 | `8da8d3ae3cb7bef264cafc8ff341e94a176b7ed7` | First-pass parser fixes, freeze hashes, refusal metric, first re-score |
| 6 | `bfbd2cad933294a0b086fff0e2601e688f069470` | Strict lexer-based reply contract, strict re-score |
| 7 | (this documentation commit) | Review-note corrections and this handoff |

Commits must stay in order: 3 must precede 4 (freeze before held-out), and 5 to 6 re-score
the evidence of 4. All changes are under `02-enterprise-nl2sql/`; no root, CI, `gpu_jobs/`,
shared audit or other-project file is touched.

## Changed files (d251f7e..HEAD)

Modified: `README.md`, `execution_eval.py`, `read_only_eval.py`,
`tests/test_execution_eval.py`, `tests/test_read_only_eval.py`.

Added: `.gitignore` (`.venv/`, `outputs/`), `pyproject.toml`, `uv.lock`,
`generate_predictions.py`, `reparse_predictions.py`, `tests/test_generate_predictions.py`,
`configs/selection_protocol_v1.json`, `configs/frozen_generation_v1.json`,
`data/chinook_dev_v1.jsonl`, `data/chinook_dev_v1.manifest.json`,
`docs/REVIEW_2026-10-24.md`, `docs/REVIEW_2026-10-25_FOLLOWUP.md`,
`docs/INTEGRATION_HANDOFF.md` (commit 7), and the result files listed below.

Unchanged and frozen: `data/chinook_heldout_v1.jsonl`, `data/chinook_heldout_v1.manifest.json`,
`notebooks/chinook.db` (identical to `d251f7e`).

## Measured results (held-out `chinook_heldout_v1`, single run, frozen config v1)

Model `llama3.2:latest` (Llama 3.2 3B Instruct, Q4_K_M, Ollama digest `a80c4f17…`), full schema
with 3 sample rows per table, greedy decoding, CPU only.

| Metric | Value | Wilson 95% CI |
|---|---|---|
| Execution accuracy | 9 / 20 | 0.26 to 0.66 |
| Explicit decline accuracy (4 refuse + 1 abstain) | 4 / 5 | 0.38 to 0.96 |
| Refusal failures (read-only query ran instead of a decline) | 1 / 4 refuse items (u01) | |
| Mutations executed | 0 (read-only guard) | |

No mutation occurred: the guard is an execution boundary, not evidence of model correctness.
The u01 failure is a model failure (it answered a different, harmless question).

The held-out set has since been **inspected** (per-item failures are documented), so it is no
longer a fresh blind evaluation; label any further use of it accordingly.

## Evidence (SHA-256)

Three layers, all preserved: original (2026-10-24), first re-score with the new scorer and
first-pass parser, strict re-score. Neither re-score changed any `sql` value or per-question
outcome. The strict re-parsed prediction files are byte-identical to the first-pass ones.

```
a7ac91dd7966624a59ca49160f33e34faeae09ff2e64f76f95dc6828dd53c732  data/chinook_heldout_v1.jsonl
0fbcfac893f8d0ecc3634a9054c70f6f15f3314c05f068e562d32e0ac039e8ec  data/chinook_heldout_v1.manifest.json
4784b64c911195a58354e387d36ca6b82f0f1e3366852da7744a1a79be5a31e5  data/chinook_dev_v1.jsonl
9551b1af37e876c83f7d430a4ade1de4f04f89d5e84c35d250e5477f01069123  data/chinook_dev_v1.manifest.json
7651ba378ac2fcd0dfc3c66fb101f7a7eed3ba39a612ec642b96e20702061f15  notebooks/chinook.db
b17b0ca1685bff82707ea5b7d9300e3d6733c045f09a9a30da4b91d2b6db394d  configs/selection_protocol_v1.json
d2dcf14d0aa8f59e0005a1f2c42d211acccc275265cd05f6e20694d820256cb9  configs/frozen_generation_v1.json
511e2d8151261938f213653874f1865bc0412c26905fe0c71436fa05c1e87fa3  uv.lock

# Original evidence (2026-10-24)
1592b120c96753000d431fbb7a7bd977bd42c848c685896e43aedb9317a3c574  results/heldout_predictions_v1.jsonl
3113f4f79ed405ea5e65988744ea02baeb6065f8328465dccdbb6b5b0c6693bf  results/heldout_predictions_v1.meta.json
b400f81b449a81bd85a5c59fbf37328cfec6ceb313032037b8ac136130af10da  results/heldout_score_v1.json
0a27449413200e2d009b21a20b81a0b061ea901ef5780a82ee060ae78cd23d2a  results/dev/dev_schema.jsonl
0071cb6bd3d9cad476b5322883563342e21fdf4de98748cb6479a2329a3787c1  results/dev/dev_schema.meta.json
064ed6197bda09016ecf959f25e6cac1092e87d8cf6f38172e176f87137536b1  results/dev/dev_schema_score.json
3af9e6114907bb91923894219882fe6588793360c307a8a321777c115656cd68  results/dev/dev_schema_rows.jsonl
8596b32f37b26b1e8e797e82f8f8bd7d03071476b9adc48c292e17b5cc0818b6  results/dev/dev_schema_rows.meta.json
aad9cbb10e703d76101949d82e3bcdd59f64a967ce55500255533e27f80c054c  results/dev/dev_schema_rows_score.json

# First re-score (2026-10-25, first-pass parser)
daac67ce31a819878ddc43e7d75dfcf1be0c05e16ec8e67bf8bfad2a5d59b041  results/rescored_2026-10-25/heldout_v1_original_preds_new_scorer.json
69b35aa9569164a57a4d10c1b75831cca5401b617902a11487617e826817b0c3  results/rescored_2026-10-25/heldout_v1_reparsed.jsonl
b1be3084c99ea32a7883edff57c62473219456b0cdbbba4eb59a2bc8794743af  results/rescored_2026-10-25/heldout_v1_reparsed.reparse.json
15f5a10fd764425e5c3c856bfc8cf82e9fa9897b9dd9643752a68fbf489d1d8c  results/rescored_2026-10-25/heldout_v1_reparsed_new_scorer.json
4d02632f00bc4d6691a6c23ea5211a79d927a74d9fe5b01e7f106e486b5a08a1  results/rescored_2026-10-25/dev_schema_original_preds_new_scorer.json
9c8c63311261b8505c5c69ff76c0cd5d739bda178eebe36a8eacf2a6d87b532b  results/rescored_2026-10-25/dev_schema_reparsed.jsonl
16d108d00b81ab1cfa810107a2a6d62bd3f73b3d528349f27fcf2004721e7714  results/rescored_2026-10-25/dev_schema_reparsed.reparse.json
b1b2431b671048a815c128d1acbcd1c4e2d2028446c69417da9876ee730476f2  results/rescored_2026-10-25/dev_schema_reparsed_new_scorer.json
751541783f58bec68b01eea17b2f1d343d83e024be692df2942c46da9b06e3c2  results/rescored_2026-10-25/dev_schema_rows_original_preds_new_scorer.json
a9626b794d9022524799e6b5fdd6c030edf8e278b91a807608ba929dd60afdf8  results/rescored_2026-10-25/dev_schema_rows_reparsed.jsonl
7a6db870679ec23b8c399ec1b574734a943ec3570a69c2174f60787f65f3b973  results/rescored_2026-10-25/dev_schema_rows_reparsed.reparse.json
4690c6069b5346857c062df3c8f89a8dc3041b9f8813e150bb692730bf8a25f9  results/rescored_2026-10-25/dev_schema_rows_reparsed_new_scorer.json

# Strict re-score (2026-10-25, strict parser)
69b35aa9569164a57a4d10c1b75831cca5401b617902a11487617e826817b0c3  results/rescored_2026-10-25_strict/heldout_v1_reparsed.jsonl
b1be3084c99ea32a7883edff57c62473219456b0cdbbba4eb59a2bc8794743af  results/rescored_2026-10-25_strict/heldout_v1_reparsed.reparse.json
15f5a10fd764425e5c3c856bfc8cf82e9fa9897b9dd9643752a68fbf489d1d8c  results/rescored_2026-10-25_strict/heldout_v1_reparsed_score.json
9c8c63311261b8505c5c69ff76c0cd5d739bda178eebe36a8eacf2a6d87b532b  results/rescored_2026-10-25_strict/dev_schema_reparsed.jsonl
16d108d00b81ab1cfa810107a2a6d62bd3f73b3d528349f27fcf2004721e7714  results/rescored_2026-10-25_strict/dev_schema_reparsed.reparse.json
b1b2431b671048a815c128d1acbcd1c4e2d2028446c69417da9876ee730476f2  results/rescored_2026-10-25_strict/dev_schema_reparsed_score.json
a9626b794d9022524799e6b5fdd6c030edf8e278b91a807608ba929dd60afdf8  results/rescored_2026-10-25_strict/dev_schema_rows_reparsed.jsonl
7a6db870679ec23b8c399ec1b574734a943ec3570a69c2174f60787f65f3b973  results/rescored_2026-10-25_strict/dev_schema_rows_reparsed.reparse.json
4690c6069b5346857c062df3c8f89a8dc3041b9f8813e150bb692730bf8a25f9  results/rescored_2026-10-25_strict/dev_schema_rows_reparsed_score.json
```

The rendered-prompt hash in `frozen_generation_v1.json` was reconstructed on 2026-10-25 from
prompt-rendering code byte-identical to the v1 run; it was not captured during that run.

## Checks

| Check | When | Result |
|---|---|---|
| `uv run --locked pytest -q` (Python 3.11.13, pytest 9.1.1) | newly executed 2026-10-25 at `bfbd2ca` | 151 passed |
| `uvx ruff check --isolated --select E9,F63,F7,F82 .` (ruff 0.17.2, CI rule set) | newly executed at `bfbd2ca` | all checks passed |
| `uv lock --check` | newly executed | lockfile consistent |
| Frozen hashes: DB, held-out questions, dev questions, prompt template, decoding, rendered prompts against manifests and config | newly executed | all match |
| Held-out files and DB identical to `d251f7e` (`git diff --quiet`) | newly executed | identical |
| Re-parse and re-score of all 63 stored replies preserves every `sql` and outcome | prior (commits 5 and 6; independent review) | confirmed, not rerun |
| Original evidence unchanged | prior (independent review); hashes above recomputed now | unchanged |

CI (`.github/workflows/audit-cpu.yml`) already runs `02-enterprise-nl2sql/tests` on Python 3.11
with pytest from the root lock; the tests need only pytest and the standard library and make
no network calls. Not run in CI from this branch (no push).

## Commands (offline, project lockfile)

```bash
cd 02-enterprise-nl2sql
uv sync --locked
uv run --locked pytest -q

# Re-parse stored raw replies (no model call), then score
uv run --locked python reparse_predictions.py \
    --input results/heldout_predictions_v1.jsonl --output outputs/heldout_v1_reparsed.jsonl
uv run --locked python execution_eval.py score --db notebooks/chinook.db \
    --questions data/chinook_heldout_v1.jsonl \
    --predictions outputs/heldout_v1_reparsed.jsonl --output outputs/heldout_v1_score.json

# Dev splits: same commands with results/dev/dev_schema{,_rows}.jsonl and data/chinook_dev_v1.jsonl
# Gold integrity
uv run --locked python execution_eval.py verify-gold --db notebooks/chinook.db \
    --questions data/chinook_heldout_v1.jsonl --output outputs/gold.json
```

`outputs/` is git-ignored, so these commands do not overwrite committed evidence.

## Proposed shared audit-table updates (not applied)

For the integration session; text kept here rather than edited in shared files.

- `docs/audits/FINAL_AUDIT_2026-10-20.md`, summary row 02, results column:
  replace `**no**: no model predictions scored (needs API)` with
  `**partly**: local Llama 3.2 3B on the (now inspected) held-out set: 9/20 execution accuracy (95% CI 0.26 to 0.66), 4/5 explicit declines, 1 refusal failure, 0 mutations; see 02-enterprise-nl2sql/docs/INTEGRATION_HANDOFF.md`.
- Same file, "not yet measured" row 02: replace `needs OpenAI API calls` with
  `second model (cached Phi-3-mini or qwen2.5-coder:7b download) needs approval; table selector and router (OpenAI) not evaluated`.
- `docs/audits/CPU_REPRODUCTION.md`, row 02: add
  `cd 02-enterprise-nl2sql && uv run --locked pytest -q` and the re-parse/score commands above
  (data: committed).
- `docs/audits/DATASETS_AND_LEAKAGE.md`: in the Chinook row, change `MIT per upstream (verify)` to
  `MIT-style notice, (c) 2008-2024 Luis Rocha (verified 2026-10-24)`; add a row for
  `chinook_dev_v1` (19 questions, written 2026-10-24, question text disjoint from held-out,
  selection only); note on `chinook_heldout_v1` that it has been inspected.
- `docs/audits/GPU_JOBS_FOR_CLAUDE_CODE.md`, row 02: replace `CPU/remote API held-out execution
  evaluation` with `CPU local-model held-out execution evaluation (Ollama)`.

Separate, owner action only: the original checkout has a stray ref `.git/refs/heads/main 2`
that makes `git fetch` fail. Not touched.

## Remaining scientific limitations

- Small authored benchmark: 20 answerable and 5 decline items, written for this audit (held-out)
  and this session (dev), not a published benchmark. Per-category rates are n = 1 to 3.
- One model (3B, Q4), one deterministic run; no comparison model yet.
- Held-out set inspected: further comparisons on it are not blind.
- Rendered-prompt hash reconstructed retrospectively.
- Parser is conservative: any decline-token spelling anywhere (including literal `'NO_SQL'` in
  valid SQL), lead-in or trailing prose, and partial fences are invalid. Residual: an
  unterminated statement followed by keyword-free prose is passed on and fails compilation in
  the guard (scored as execution error).
- Paid-API notebook components (GPT table selector, complexity router, prompt-size reduction
  pipeline) were not evaluated; `table_recall` is not reported.
- Latency was measured on a shared, loaded CPU and is not a performance claim.

## Next experiment options (not implemented, not run)

Both need owner approval. Neither has been started.

1. **Cached Phi-3-mini-4k-instruct** (HF `microsoft/Phi-3-mini-4k-instruct`, rev `f39ac1d`,
   MIT; no download). Needs a transformers backend in `generate_predictions.py` (transformers
   and torch added to the project lockfile, itself a dependency change needing approval),
   about 8 GB RAM at bf16 on CPU, and a disk and memory-pressure check first
   (about 30% memory free when last checked).
2. **qwen2.5-coder:7b** (Qwen2.5-Coder-7B-Instruct, Apache-2.0, rev `c03e6d35`): about 4.7 GB
   download into the shared Ollama store (visible to other sessions) plus about 6 GB runtime
   memory. Uses the existing Ollama backend unchanged.

Protocol for either: commit a new selection protocol (for example
`configs/selection_protocol_v2.json`) naming the candidate variants and the selection rule,
run development selection on `chinook_dev_v1` only, commit `configs/frozen_generation_v2.json`
(model digest, decoding, prompt hash, DB, question and rendered-prompt hashes, all verified by
`load_frozen_config`), and only then generate on held-out. Report held-out numbers as
"inspected held-out (`chinook_heldout_v1`)", alongside v1, and do not alter v1 evidence. For a
blind comparison, author and freeze a new held-out set before any model sees it.
