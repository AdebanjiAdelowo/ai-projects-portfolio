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
| `tests/test_operation_schema.py`, `tests/test_nl_parser.py`, `tests/test_evaluate_cli.py` | Offline synthetic tests |
| `results/*.json` | Historical outputs (original parser `83aeae7`) |
| `results/post_review/*.json` | Post-review outputs (held-out already inspected) |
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

## Historical results (2026-10-24, CPU, original parser `83aeae7`)

These are the only pre-inspection held-out figures. They are superseded for current
code by the post-review section below but are kept unchanged as the historical record.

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

## LLM parser: PENDING (no performance claim)

No TinyLlama evaluation has been run, and no accuracy is claimed for it. The only
observation is a two-question smoke test (bfloat16 on CPU, load average about 19):
291 s and 476 s per question, and neither question was parsed correctly. This is a
latency observation, not a result. The default dtype is now float32.

Not run because memory was 30% free (about 5.4 GB) and float32 needs about 4.4 GB,
with load average about 19 from other sessions. When the machine is idle:

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-04/04-data-analyst-agent
uv sync --group dev --group llm
HF_HUB_OFFLINE=1 uv run python evaluate.py --split dev --layer nl --parser llm
HF_HUB_OFFLINE=1 uv run python evaluate.py --split heldout --layer nl --parser llm
# writes results/post_review/{dev,heldout}_nl_llm.json; label any result post-review
```

The dev run excludes the 8 few-shot task ids. Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
revision `fe8a4ea1`, Apache-2.0, already in the shared HF cache (2.1 GB); nothing is
downloaded (`local_files_only=True`). Phi-3-mini (also cached, MIT) was not used:
about 7.6 GB in bf16 exceeds free memory.

## Tests

Current (`137c4be` and later): `uv run --group dev pytest -q -p no:cacheprovider tests`
gives 129 passed, offline, with no GPU and no model load (83 at `693dbf2`, before the
review fixes). Coverage: executor vs independent checker on a synthetic CSV (37 specs),
missing-value tokens, rejection statuses, rule parser on a dataset unrelated to either
split (including the review's multi-condition and arithmetic cases), LLM-output
interpretation of code-like text, few-shot ids from dev only, task file integrity,
dataset checksum verification, output-path protection (symlinks, hard links, `..`,
protected directories, byte-for-byte unchanged inputs), and a static AST check that the
parsers and evaluator call no `eval`/`exec`/`compile`/`__import__`/`open`/`getattr`/
`query` and import no `subprocess`/`pickle`/`importlib`. The frozen-answer test skips
when `data/` is absent (as in CI).

## Proposed shared-infrastructure changes (not applied)

1. Original checkout has a broken ref `.git/refs/heads/main 2` (likely a macOS or
   iCloud duplicate) that makes `git fetch` fail with `bad object refs/heads/main 2`.
   Inspect, then remove that file.
2. CI: no workflow change needed. `04-data-analyst-agent/tests` already runs and only
   needs pandas and pytest, which the lock file pins (pandas 2.3.3, pytest 9.1.1).
3. Audit table and blocker B3: see "Integration handoff" below for the current
   proposed text (supersedes the earlier 44/45-only wording).

## Limitations

- Small task sets (45 held-out questions); intervals are wide.
- Questions are author-written and templated; no crowd or user paraphrases.
- Schema excludes group-by, comparison filters, percentages, joins, plots and
  forecasts; those are rejected rather than answered.
- No evaluation of the LangChain agent itself (needs a paid API and a sandbox).
- No prompt-injection testing beyond the injected-instruction questions in the
  unsupported category.
- Conservative refusals: the post-review parser refuses any question with more than
  one condition, an unresolvable number, or arithmetic, rounding, ratio or ranking
  words ("top", "first", "percent"). Some valid questions are refused, and refusal
  reasons can be wrong (h34, h37). Refusals fail closed: no value is returned.
- The held-out set has been inspected (original run and review). Post-review held-out
  figures are not blind evidence, and the two refusal-reason failures must not be
  tuned away using held-out feedback.

## Review fixes, 2026-10-25

The original held-out figures above (parser at `83aeae7`, files `results/*.json`)
are preserved unchanged. Everything below is **post-review (held-out already
inspected)** and is not blind evidence.

| Finding | Fix | Commit |
|---|---|---|
| 1. Extra conditions and arithmetic silently dropped ("Rome and month 2" returned the Rome count; "average temperature plus 100" returned the plain mean) | Parser collects every categorical value and number (each span once) and refuses as `unsupported` on more than one condition, an unresolvable number, or arithmetic, rounding, ratio or ranking words. Schema unchanged. | `07851fe` |
| 2. Dataset checksum not verified when scoring | `load_tasks` hashes the CSV bytes, compares with `dataset.sha256`, fails on missing, malformed or mismatched checksum or missing file, and parses the hashed bytes. Adds `--tasks` for custom task files. | `b21f2d8` |
| 3. Output could overwrite inputs | Output validated before data or model loading: new `.json` only, no symlinks (incl. dangling), no existing file (covers hard links, tasks, sources, all results), resolved path outside data/, tasks/, tests/, notebooks/ and custom input directories (case-insensitive); created with `O_CREAT\|O_EXCL`. New runs default to `results/post_review/` with `evidence_label`. | `dd3a170` |

All regression tests use synthetic frames or temporary files; none read either split.

Post-review evaluation (`results/post_review/`). Rule parser last changed at
`07851fe`; executor (`safe_baseline.py`) unchanged since `83aeae7`; evaluator at
`dd3a170`; runs produced from tree `dd3a170`:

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

## Offline reproduction

Datasets are fetched once (network), or imported from verified copies; everything
after that is offline. Evaluation outputs must be new files: the evaluator refuses to
overwrite existing results, so reproductions write to a scratch directory and are
compared with the committed evidence.

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-04/04-data-analyst-agent
uv sync --group dev --offline
uv run python fetch_data.py            # or: --from-dir DIR with penguins.csv and auto+mpg.zip
uv run python tasks/independent_check.py --verify
uv run --group dev pytest -q -p no:cacheprovider tests

# Post-review (current code). Compare with results/post_review/*.json.
OUT=$(mktemp -d)
for s in dev heldout; do
  uv run python evaluate.py --split $s --layer operation --output $OUT/${s}_operation.json
  uv run python evaluate.py --split $s --layer nl --parser rules --output $OUT/${s}_nl_rules.json
done

# Historical 44/45 (original parser 83aeae7), in an isolated extracted copy.
# That commit's evaluator writes into the copy's results/, never into this tree.
OLD=$(mktemp -d)
git -C .. archive 83aeae7 04-data-analyst-agent | tar -x -C "$OLD"
cp data/penguins.csv data/auto_mpg.csv "$OLD/04-data-analyst-agent/data/"
(cd "$OLD/04-data-analyst-agent" && uv sync --group dev --offline \
  && uv run python evaluate.py --split heldout --layer nl --parser rules)
# Compare with results/heldout_nl_rules.json, ignoring latency_s fields.
```

`pyproject.toml` and `uv.lock` are identical at `83aeae7` and HEAD, so both trees use
the same pinned environment (pandas 2.3.3, pytest 9.1.1).

## Integration handoff (2026-10-25)

Base: `origin/audit/nine-projects-2026-10@d251f7e`. Branch `review/project-04`.
Every change is inside `04-data-analyst-agent/`.

Cherry-pick order (oldest first). The branch is linear on `d251f7e` with no merges, so
applying these in order onto an unchanged `d251f7e` reproduces this branch's tree; if
the integration branch has moved, conflicts can only arise inside `04-data-analyst-agent/`:

1. `4292816` freeze dev and held-out tasks with independent answers
2. `83aeae7` strict operation schema, rule and schema-restricted LLM parsers
3. `693dbf2` record held-out evaluation and pending LLM run
4. `07851fe` refuse extra conditions and arithmetic (review finding 1)
5. `b21f2d8` verify dataset SHA-256 before scoring (review finding 2)
6. `dd3a170` validate evaluator output before loading data or models (finding 3)
7. `137c4be` record post-review evaluation separately
8. the documentation commit that adds this handoff (latest commit on the branch)

Equivalent: `git cherry-pick d251f7e..review/project-04`.

Evidence files (SHA-256):

| File | SHA-256 |
|---|---|
| `tasks/dev_tasks.json` | `8b787e78b4916e5c2fb062f20b5153ccca84b2f850d614a7b5428bc5a909855c` |
| `tasks/heldout_tasks.json` | `af96d58b936570f961ad48927e6e94cc23f3b4352d26ef5da4cec0b9d004dbf4` |
| `results/dev_operation.json` (historical) | `8a86af74e9af33ccd138a9194759efa0f3fbab2a1abd2eac57bfbde0140808ed` |
| `results/dev_nl_rules.json` (historical) | `01ca3f61c0c8b47a9175c4b32a12717b44957ac2d39d53c120da0dc737195752` |
| `results/heldout_operation.json` (historical) | `8a11d27d75a5f9005fda7c4b03afe56691b6d1329030f7f441b3c367a00b1b61` |
| `results/heldout_nl_rules.json` (historical, 44/45) | `1e94d4519c2b37252c2de7488deb00c72ea902faf78a27ca6229cd60984c3cd0` |
| `results/post_review/dev_operation.json` | `4e57ac8e4b82a55c1eb7dc6f994e1f3f31467d017fd9e2aaa2b21b16ebf4718c` |
| `results/post_review/dev_nl_rules.json` | `e582461fbfdb997f4e960104871140a3dca6b49b9c39ee4df4e69c1a9745a481` |
| `results/post_review/heldout_operation.json` | `ac07a50a6a48719e3b4d237e8c2acb2036bd10892a9445cb2558ffcc5fa876d1` |
| `results/post_review/heldout_nl_rules.json` (43/45) | `5f74c5a514aaf820caa956af482cae051df35960530620593c3da659a9c73b3f` |
| `data/penguins.csv` (not committed) | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |
| `data/auto_mpg.csv` (not committed, derived) | `31098be308e6f601a54eb2608b8c89feeb7568353050df893c610f16009b86be` |

Proposed shared updates, for the integration session to apply (safe baseline only):

`docs/audits/FINAL_AUDIT_2026-10-20.md`, row 04:

```
| 04 | Data analyst agent | yes: non-executing baseline; unsafe agent gated | yes (CI) | partial: safe baseline only. Frozen dev (Palmer Penguins, CC0) and held-out (UCI Auto MPG, CC BY 4.0) tasks; executor 40/40 held-out; rule parser 44/45 held-out originally, 43/45 post-review (held-out already inspected); 0/17 unanswerable questions answered. LLM parser pending; LangChain agent not evaluated | no |
```

`docs/audits/ISSUES_2026-10-20.md`, B3, replace with two rows:

```
| B3 | Data analyst task set (safe baseline) | 04 | resolved for the safe baseline: Palmer Penguins (CC0) and UCI Auto MPG (CC BY 4.0), SHA-256 pinned; frozen tasks with independently computed answers (04-data-analyst-agent/tasks/) |
| B3a | Kaggle climate insights dataset licence | 04 | open: the notebook still uses goyaladi/climate-insights-dataset, licence unverified; not used by the safe baseline |
```

No CI workflow change is needed: `04-data-analyst-agent/tests` already runs in the
offline job and needs only pandas and pytest, which the shared lock file pins.

Remaining blockers:

- TinyLlama evaluation PENDING (resources; commands above). No performance claim.
- LangChain agent evaluation needs a paid API and a sandbox (shared blocker B4).
- Kaggle climate dataset licence (B3a above).
- Broken `refs/heads/main 2` in the original checkout prevents `git fetch`; owner or
  integration session to inspect and remove. Not touched here.
