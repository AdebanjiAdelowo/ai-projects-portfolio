# Project 04 session notes, 2026-10-24

Branch `review/project-04`, worktree `~/Documents/GitHub/ai-portfolio-sessions/project-04`,
based on `origin/audit/nine-projects-2026-10@d251f7e` (confirmed current with `git ls-remote`).

Scope: evaluate the safe, non-executing baseline on CPU. The LangChain pandas agent
stays disabled and no model-generated Python is executed anywhere in this work.

## What was added

| File | Purpose |
|---|---|
| `fetch_data.py` | Stdlib downloader; SHA-256 pinned; writes git-ignored `data/` |
| `tasks/dev_tasks.json`, `tasks/heldout_tasks.json` | Frozen tasks (43 dev, 51 held-out) |
| `tasks/independent_check.py` | Stdlib-only reference answers (no pandas, no shared code) |
| `safe_baseline.py` | Closed operation schema + executor; legacy API kept |
| `nl_parser.py` | Rule parser, developed on dev questions only |
| `llm_parser.py` | TinyLlama parser restricted to JSON specs; output never executed |
| `evaluate.py` | Operation layer and NL layer scored separately |
| `results/*.json` | Per-task outputs of the runs below |
| `pyproject.toml`, `uv.lock` | Project uv environment (`llm` group optional) |

## Datasets (verified 2026-10-24)

| Split | Dataset | Provenance | Licence | Rows | Missing |
|---|---|---|---|---|---|
| dev | Palmer Penguins | `allisonhorst/palmerpenguins@8957207b`, `inst/extdata/penguins.csv`, SHA-256 `f204db2c…` | CC0 1.0 (repo LICENSE.md) | 344 | 2 per measurement column, 11 `sex` |
| held-out | UCI Auto MPG | UCI id 9 zip SHA-256 `5fc15075…`, `auto-mpg.data` `48b830e1…`; derived CSV `31098be3…` | CC BY 4.0 (UCI page) | 398 | 6 `horsepower` |

Attribution for Auto MPG: Quinlan, R. (1993), via the UCI Machine Learning Repository.
Source data is not committed.

## Protocol and integrity

1. `4292816` froze both task files (questions, gold specs, expected answers) before any
   parser code existed.
2. `83aeae7` committed the schema, both parsers and the evaluator. Rules and few-shot
   examples use dev questions only. Dev scores after that are tuning scores, not evidence.
3. The held-out split was then run once per evaluated parser. The single held-out
   failure was **not** fixed afterwards.
4. Expected answers: stdlib checker, cross-checked with awk (penguin mean body mass,
   Gentoo mean, Auto MPG mean horsepower, origin-3 mean mpg) and published summary
   values.

Caveat: the same author wrote the held-out questions and the parser, so the held-out
questions were known while writing rules. The held-out dataset differs (no shared
columns or values), which limits but does not remove this optimism. Treat the
rule-parser held-out figures as an upper bound for this question style.

## Results (new evidence, 2026-10-24, CPU)

Operation layer (gold spec through executor vs independent reference):

| Split | Specs | Correct | Wilson 95% |
|---|---|---|---|
| dev | 35 | 35 | |
| held-out | 40 | 40 | 0.912 to 1.000 |

This measures executor correctness only (numeric ops, missing values, filters,
invalid columns and malformed specs), not language understanding.

NL layer, rule parser:

| Split | Questions | End to end | Parse accuracy (answerable) | Rejection accuracy | Answered an unanswerable question |
|---|---|---|---|---|---|
| dev (tuned) | 37 | 37/37 | 24/24 | 13/13 | 0 |
| held-out | 45 | 44/45 (0.884 to 0.996) | 28/28 (0.879 to 1.000) | 16/17 | 0/17 |

Held-out by category: numeric 12/12, categorical 4/4, filter 7/7, missing 5/5,
invalid 6/6, unsupported 10/11. The failure was h37 "Average mpg per origin"
(group-by): rejected as `invalid_input` instead of `unsupported`. It failed closed (no
value returned) but with the wrong reason. h45 ("What percentage...") was rejected
correctly only because no operation keyword matched; the parser has no explicit
percentage rule.

Interpretation: the rule parser handles the narrow, templated question style of
these tasks. It does not show general natural-language understanding; paraphrases
using unseen vocabulary ("fuel economy" for mpg) would fail.

## LLM parser: PENDING

Smoke test only (not a result): TinyLlama-1.1B-Chat, bfloat16 on CPU, two dev
questions took 291 s and 476 s each while the machine load average was about 19.
"What is the median flipper length?" was wrongly rejected; "Forecast body mass for
2010." produced `{"operation": "forecast", ...}`, which the schema validator rejects
as `unsupported` (fail-closed, but a parse error). The default dtype is now float32.

Not run because memory was 30% free (about 5.4 GB) and float32 needs about 4.4 GB,
with load average about 19 from other sessions. When the machine is idle:

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-04/04-data-analyst-agent
uv sync --group dev --group llm
HF_HUB_OFFLINE=1 uv run python evaluate.py --split dev --layer nl --parser llm
HF_HUB_OFFLINE=1 uv run python evaluate.py --split heldout --layer nl --parser llm
```

The dev run excludes the 8 few-shot task ids. Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
revision `fe8a4ea1`, Apache-2.0, already in the shared HF cache (2.1 GB); nothing is
downloaded (`local_files_only=True`). Phi-3-mini (also cached, MIT) was not used:
about 7.6 GB in bf16 exceeds free memory.

## Tests

`uv run --group dev pytest -q -p no:cacheprovider tests` gives 83 passed (offline, no GPU,
no model load). They cover executor vs independent checker agreement on a synthetic
CSV (37 specs), missing-value tokens, rejection statuses, rule parser behaviour on a
dataset unrelated to either split, LLM-output interpretation (including code-like
text), few-shot ids coming from dev, task file integrity, and a static AST check
that the parsers and evaluator call no `eval`/`exec`/`compile`/`__import__`/`open`/
`getattr`/`query` and import no `subprocess`/`pickle`/`importlib`. The frozen-answer
test skips when `data/` is absent (as in CI).

## Proposed shared-infrastructure changes (not applied)

1. Original checkout has a broken ref `.git/refs/heads/main 2` (likely a macOS or
   iCloud duplicate) that makes `git fetch` fail with `bad object refs/heads/main 2`.
   Inspect, then remove that file.
2. CI: no workflow change needed. `04-data-analyst-agent/tests` already runs and only
   needs pandas and pytest, which the lock file pins (pandas 2.3.3, pytest 9.1.1).
3. `docs/audits/FINAL_AUDIT_2026-10-20.md`, row 04, suggested replacement:
   `| 04 | Data analyst agent | yes: non-executing baseline; unsafe agent gated | yes (CI) | partial: frozen dev/held-out tasks; rule parser 44/45 held-out; LLM parser pending | no |`
4. `docs/audits/ISSUES_2026-10-20.md` B3: mark resolved for the safe baseline
   (Palmer Penguins CC0, UCI Auto MPG CC BY 4.0, tasks frozen). The original Kaggle
   climate dataset's licence remains unverified; the notebook still references it.

## Limitations

- Small task sets (45 held-out questions); intervals are wide.
- Questions are author-written and templated; no crowd or user paraphrases.
- Schema excludes group-by, comparison filters, percentages, joins, plots and
  forecasts; those are rejected rather than answered.
- No evaluation of the LangChain agent itself (needs a paid API and a sandbox).
- No prompt-injection testing beyond the injected-instruction questions in the
  unsupported category.

## Review fixes, 2026-10-25

The original held-out figures above (parser at `83aeae7`, files `results/*.json`)
are preserved unchanged. Everything below is **post-review (held-out already
inspected)** and is not blind evidence.

| Finding | Fix | Commit |
|---|---|---|
| 1. Extra conditions and arithmetic silently dropped ("Rome and month 2" returned the Rome count; "average temperature plus 100" returned the plain mean) | Parser collects every categorical value and number (each span once) and refuses as `unsupported` on more than one condition, an unresolvable number, or arithmetic, rounding, ratio or ranking words. Schema unchanged. | `07851fe` |
| 2. Dataset checksum not verified when scoring | `load_tasks` hashes the CSV bytes, compares with `dataset.sha256`, fails on missing, malformed or mismatched checksum or missing file, and parses the hashed bytes. Adds `--tasks` for custom task files. | `b21f2d8` |
| 3. Output could overwrite inputs | Output validated before data or model loading: new `.json` only, no symlinks (incl. dangling), no existing file (covers hard links, tasks, sources, all results), resolved path outside data/, tasks/, tests/, notebooks/ and custom input directories (case-insensitive); created with `O_CREAT|O_EXCL`. New runs default to `results/post_review/` with `evidence_label`. | `dd3a170` |

All regression tests use synthetic frames or temporary files; none read either split.

Post-review evaluation (`results/post_review/`, parser at `dd3a170`):

| Split | Layer | Result |
|---|---|---|
| dev | operation | 35/35 |
| dev | nl, rules | 37/37 (tuned split) |
| held-out | operation | 40/40 |
| held-out | nl, rules | 43/45 end to end (Wilson 0.852 to 0.988); parse accuracy 28/28; rejection 15/17; 0/17 answered unanswerable |

Change versus the original run: h34 "Median top speed" moved from correct
(`invalid_input`) to `unsupported`, because the new ranking rule matches "top".
It still fails closed. h37 (group-by, wrong rejection type) is unchanged. Neither
was tuned away, since the held-out set has been inspected.

TinyLlama remains PENDING (commands above; outputs now default to
`results/post_review/` and must be new files).
