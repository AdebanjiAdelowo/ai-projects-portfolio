# Project 03 review notes (branch `review/project-03`, 2026-10-24 to 2026-10-25)

Session notes for the integration pass. Base: `origin/audit/nine-projects-2026-10` at `d251f7e`.
Environment: `uv sync --extra data` in this directory (Python 3.11, versions pinned to
`.github/workflows/audit-cpu-requirements.lock.txt`; `xlrd` only for reading the Taiwan `.xls`).

## 1. Reproduction of existing raw-feature baselines (measured, CPU)

- `scripts/make_synthetic_dataset.py` regenerates `data/synthetic_pairs_v1.csv` byte-identically
  (SHA-256 `dbfb1a38c4ef018186db6f95bfa1aec18e39eb71e913af6b8c186b87781be9b2`).
- `raw_feature_baseline.py --cv-repeats 10` reproduces `results/raw_baseline_grouped_cv_v1.json`
  exactly (JSON equality). 58/58 pre-existing tests passed before any change.

## 2. Inspection findings

| Area | Finding | Action |
|---|---|---|
| Customer grouping | `StratifiedGroupKFold` on `customer_id` (305 customers, 500 rows); overlap asserted per fold. Correct. Products are shared across folds, which is fine: product is an attribute of the request. | none |
| Identifier exclusion | Regex `(^\|_)(id\|idx\|index)$` catches `ID`, `customer_id`, `client_idx` but not `CustomerID`, `SK_ID_CURR`, `uuid`, `loan_number`. Widening it would flag ordinary columns (`paid`). | documented; real-data harness drops ids by explicit schema |
| Calibration reference | `majority` (`most_frequent`) outputs hard 0/1 probabilities, so its Brier/ECE (0.334) is its error rate and overstates every model's calibration gain. | added `prior` baseline: Brier 0.222, ECE 0.000 |
| Uncertainty | "± std over 10 fold seeds" reuses the same 500 rows; it measures partition variance only (e.g. logistic ROC-AUC ±0.003). | added customer cluster-bootstrap 95% CI: logistic ROC-AUC [0.913, 0.963] |
| No-information ranking | Per-fold base rates differ slightly, which gave the prior a spurious OOF ROC-AUC (~0.38-0.54 in a test). | ROC-AUC = n/a, AP = prevalence for `majority`/`prior` |
| ECE | Equal-width 10 bins on 500 rows; noisy, no reliability diagram. | documented |
| Target | Synthetic labels are a threshold rule on the inputs; tree models near 0.98 balanced accuracy is expected and is not credit-risk evidence. | unchanged; README already says so |

New result file: `results/raw_baseline_grouped_cv_v2.json` (v1 kept; every v1 model score identical).

## 3. Real credit datasets: provenance and suitability (inspected 2026-10-24, evaluated 2026-10-25)

Both downloaded from UCI into the session scratchpad only (not committed). Licence from the UCI
dataset pages on 2026-10-24.

| | Default of Credit Card Clients (Taiwan) | South German Credit | Statlog Australian |
|---|---|---|---|
| UCI id / DOI | 350 / 10.24432/C55S3H | 522 / 10.24432/C5X89F | 143 / 10.24432/C59012 |
| Licence | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 |
| Source / citation | Yeh & Lien (2009), *Expert Syst. Appl.* | Groemping (2019), Beuth Report 4/2019, correcting Statlog German | Quinlan |
| Zip SHA-256 | see section 6 (5.5 MB) | see section 6 (13 KB) | not downloaded |
| Rows / positives | 30,000 / 6,636 default (22.1%) | 1,000 / 300 bad (30%, oversampled) | 690 |
| Target meaning | Default payment in Oct 2005 (behavioural, 1-month horizon; exact delinquency rule not specified) | Credit contract not complied with ("bad") | Approval class, meaning undocumented |
| Measures | **Default risk of existing card holders** (behaviour score) | **Default risk of granted loans** (application score) | Approval decision, but anonymised |
| Feature timing | Limit, demographics, Apr-Sep 2005 bills/payments/delay status: all before the target month | Application-time attributes (account status, history, purpose, amount, duration, ...) | unknown (symbols) |
| Grouping ids | `ID` unique per row (one row per client); 56 feature-identical rows (35 with same target) | none; 0 duplicate rows | none |
| Data issues | Undocumented codes: EDUCATION 0/5/6, MARRIAGE 0, PAY_* -2 and 0 | Bad credits oversampled ~6x vs population; 1973-1975 | attributes meaningless symbols |
| Protected attributes | SEX, MARRIAGE, AGE | personal_status_sex, age, foreign_worker | unknown |
| Verdict | **Recommended primary** | **Recommended secondary** (small, application-time) | rejected: target meaning unverifiable |

Key point for the target decision (approved by the owner on 2026-10-25 as a separately
labelled default-risk task): **neither real dataset contains approval decisions.** Both record
whether credit that *was granted* was repaid, so they measure default risk on an
already-approved population (selection bias: rejected applicants are absent). The project's
current target, `approved`, is a synthetic rule. Evaluating on these datasets means adding a
**default-prediction** task alongside the synthetic approval demo, not validating the approval
model. Embedding models cannot be run on them without new text templates (out of scope for CPU
and not requested).

Not considered: Kaggle "Give Me Some Credit" and Home Credit (competition rules restrict use),
Lending Club (licence unclear, large).

## 4. Real default-risk evaluation: `scripts/real_credit_eval.py` (measured 2026-10-25)

- Verifies the zip and member SHA-256, then the exact column names and order, integer values,
  no missing cells, a 0/1 target, and the declared row and positive-class counts
  (30,000 / 6,636 and 1,000 / 300).
- Target 1 = default / bad. ids and target never enter features (tested).
- One stratified 60/20/20 train/validation/test split, seed 20261024, grouped so feature-identical
  rows share a partition, frozen to `splits/<dataset>_split_v1.json` (row ids only, no data).
  Loading a manifest is strict: exactly train/validation/test, nonempty partitions, integer ids
  present in the data, no id repeated within or across partitions, complete coverage, and no
  duplicate-feature group split across partitions.
- Models: majority, prior, logistic (C in {0.01, 0.1, 1, 10}), HistGradientBoosting (16-config grid:
  2 learning rates x 2 leaf counts x 2 minimum leaf sizes x 2 L2 values, native categoricals).
  Selection by validation log loss only; test scored once.
- Categorical encoders (one-hot for logistic, ordinal for boosting) are fitted inside each
  pipeline on the training partition only. A validation/test category unseen in training becomes
  all zeros (one-hot) or missing (boosting's missing-value branch); the result reports how many
  validation and test rows contain one.
- Test metrics: ROC-AUC, PR-AUC, Brier, log loss, ECE, balanced accuracy; group bootstrap 95% CI;
  paired bootstrap of GBM minus logistic for ROC-AUC and Brier. These intervals resample test rows
  around fixed, already fitted predictions: they cover test-sample variability only, not
  variability from refitting on another training sample or from hyperparameter selection. The
  output JSON states this in `interval_scope`. The same holds for the synthetic customer-bootstrap
  intervals in section 2 (out-of-fold predictions of fold seed 0).
- Output safety, checked before any data is read or model fitted and again just before writing:
  `--output` must not exist (existing results are never replaced; use a new versioned name), must
  not be a symlink (including a dangling one), and must not resolve to the source archive or the
  split manifest after resolving symlinks and `..`, compared case-insensitively for the default
  macOS file system. `--manifest` must not alias the source (including hard links). The result and
  a new manifest are created with exclusive-create opens, so a file appearing mid-run is not
  overwritten either. Case-insensitive matching may refuse two genuinely different paths that
  differ only by case on a case-sensitive file system; that is deliberate.
- `--drop-protected` sensitivity run without sex/marital status/age (and foreign_worker).
- Tested offline on synthetic tables in both layouts: permuting test labels or changing test-only
  feature values leaves selection and validation loss unchanged; malformed manifests (including
  one test id replaced by an existing train id) are rejected; schema and count violations are
  rejected. A no-fit dry run on both pinned real sources passes schema, counts and split checks
  (Taiwan 17,999 / 6,001 / 6,000; South German 600 / 200 / 200; no unseen categories).

Reproduction commands: section 6.

Status: **MEASURED 2026-10-25** after owner approval (default-risk task, labelled separately from
the synthetic approval task). Run from commit `fcf1595` with the cached, SHA-verified UCI zips;
`OMP_NUM_THREADS=2`, `nice -n 10` (machine load average ~18 from other sessions); wall time 20 s
(South German) and ~61 s per Taiwan run, peak RSS < 240 MB. No GPU, no paid services.

Full SHA-256 hashes of every evidence and split file: section 6.

Test-set results (95% bootstrap CI conditional on the fitted models):

| Dataset | Prior Brier | Logistic ROC-AUC / Brier | HistGBM ROC-AUC / Brier | Paired GBM - logistic ROC-AUC |
|---|---|---|---|---|
| Taiwan (6,000 test rows) | 0.172 | 0.723 [0.705, 0.741] / 0.147 | 0.771 [0.755, 0.786] / 0.136 | +0.048 [0.036, 0.059] |
| Taiwan, no sex/marriage/age | 0.172 | 0.722 [0.705, 0.740] / 0.147 | 0.769 [0.753, 0.783] / 0.136 | +0.047 [0.035, 0.059] |
| South German (200 test rows) | 0.210 | 0.737 [0.665, 0.810] / 0.183 | 0.727 [0.652, 0.795] / 0.193 | -0.010 [-0.051, 0.030] |

Interpretation: on this fixed split, Taiwan boosting outperformed logistic regression (paired
ROC-AUC and Brier intervals exclude zero). South German Credit showed no clear difference (both
paired intervals include zero); this is not evidence of equivalence.

Checks: rerunning South German from the frozen manifest into a scratch output gave an identical
JSON; manifests were byte-identical before and after; 0 unseen categories in validation/test.

Caveats: selected settings at grid edges (Taiwan HistGBM: smallest learning rate, leaf count and
min leaf; Taiwan no-protected logistic C = 10, the largest; South German HistGBM min leaf 100, the
largest). Grids were not widened after test scoring, to avoid test-influenced retuning; a wider
grid would need a new versioned run and should be justified on validation only. Single split;
intervals exclude refit/selection variance; no fairness assessment; Taiwan target is a one-month
horizon; South German probabilities reflect a bad-oversampled sample.


## 5. Proposed shared-file updates (for the integration session; not applied here)

**`docs/audits/FINAL_AUDIT_2026-10-20.md`**

- Per-project status, replace row 03 with:
  `| 03 | Bank customer risk engine | yes: leakage-guarded raw baselines, regenerated data; frozen-split real default-risk baselines | yes (CI) | **partly**: synthetic claim (raw fields beat the embeddings) plus a separate real default-risk task on two UCI datasets; approval model and embeddings not validated on real data | no (synthetic approval labels; no fairness or deployment validation) |`
- Verified results, append to the existing 03 row: `v2 adds a base-rate (prior) reference, Brier 0.222, and customer-bootstrap CIs (logistic ROC-AUC [0.913, 0.963]); file raw_baseline_grouped_cv_v2.json`.
- Verified results, add two rows (measured on CPU 2026-10-25):
  - `| 03 | Default of Credit Card Clients (UCI 350), default among granted credit; frozen 60/20/20 split, test n=6,000 | HistGBM ROC-AUC 0.771 [0.755, 0.786], Brier 0.136; logistic 0.723 [0.705, 0.741], 0.147 | prior Brier 0.172; paired HistGBM - logistic ROC-AUC +0.048 [0.036, 0.059] | 03-.../results/real_taiwan_default_v1.json |`
  - `| 03 | South German Credit (UCI 522), same protocol, test n=200 | logistic ROC-AUC 0.737 [0.665, 0.810]; HistGBM 0.727 [0.652, 0.795] | prior Brier 0.210; paired -0.010 [-0.051, 0.030], no clear difference | 03-.../results/real_south_german_default_v1.json |`
- Per-project findings, append to the 03 paragraph: "A separate task measures repayment default
  on two public UCI datasets (CC BY 4.0) with frozen splits and validation-only selection. On the
  card data boosting outperformed logistic regression on the fixed split; on South German Credit
  there was no clear difference. Both datasets contain only granted credit, so they do not validate
  the approval model, and the embedding pipeline was not run on them. Intervals are conditional on
  the fitted models; one split; no fairness or deployment validation."

**`docs/audits/DATASETS_AND_LEAKAGE.md`**, add after the 03 synthetic row:

- `| 03 | Default of Credit Card Clients (30,000) | UCI 350, doi:10.24432/C55S3H; zip SHA-256 56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602; .xls SHA-256 30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933 | CC BY 4.0 | no (split ids and metrics only) | ID unique per row; 56 feature-identical rows kept within one partition; exact schema and 6,636 positives checked; undocumented codes (EDUCATION 0/5/6, MARRIAGE 0, PAY_* -2/0) kept as observed; split splits/taiwan_split_v1.json |`
- `| 03 | South German Credit (1,000) | UCI 522, doi:10.24432/C5X89F; zip SHA-256 0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551; .asc SHA-256 5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f | CC BY 4.0 | no (split ids and metrics only) | 0 duplicate rows; no person ids; 300 bad credits (oversampled); exact schema and counts checked; split splits/south_german_split_v1.json |`

**`docs/audits/ISSUES_2026-10-20.md`**, replace the L6 status cell with:
"DOCUMENTED. Separate real default-risk task MEASURED 2026-10-25 on UCI 350 and 522 (frozen
splits, validation-only selection; `03-.../results/real_*_v1.json`). External validity of the
synthetic approval label remains open: no public dataset with approval decisions and a verifiable
target meaning was found."

**`docs/audits/CPU_REPRODUCTION.md`**: the 03 row writes to the committed
`results/raw_baseline_grouped_cv_v1.json`; change its `--output` to a temporary path and add the
real default-risk commands from section 6.

**CI**: no change. `03-bank-customer-risk-engine/tests` is already collected; the tests need no
network, GPU or `xlrd` (about 35 s locally).

**Main checkout (owner action)**: Git ref `refs/heads/main 2` (a Finder/iCloud duplicate) makes
`git fetch` fail with "bad object". Left untouched by this session.

## 6. Integration handoff

**Branch** `review/project-03`, worktree `~/Documents/GitHub/ai-portfolio-sessions/project-03`,
base `d251f7ecbc00396d88028791a1ebce7ef8bfa5f6` (`origin/audit/nine-projects-2026-10`). The
independently reviewed head was `7027f19182dbdafcbd214fbd474abd6bd72c4c73`; one documentation
commit follows it (this file and README only). All changes are inside
`03-bank-customer-risk-engine/`.

**Cherry-pick order** (oldest first; each applies on the previous):

| # | Commit | Summary | Files |
|---|---|---|---|
| 1 | `2abb01f284b7db09e9ec142c99db1e9411297175` | prior baseline, customer cluster-bootstrap CIs, uv env | M README.md, A pyproject.toml, M raw_feature_baseline.py, A results/raw_baseline_grouped_cv_v2.json, M tests/test_raw_feature_baseline.py, A uv.lock |
| 2 | `b9ca72ac59215570bb069d706d748e4a5cd06e71` | real-data harness and notes | A REVIEW_NOTES_2026-10.md, A scripts/real_credit_eval.py, A tests/test_real_credit_eval.py |
| 3 | `f358c32fd12c1972954ad8d4597df12d485f1935` | strict manifests, train-only encoding, schema/count checks, interval scope | M README.md, M REVIEW_NOTES_2026-10.md, M raw_feature_baseline.py, M scripts/real_credit_eval.py, M tests/test_real_credit_eval.py |
| 4 | `fcf15954392bd97fba9057e3c77c2e15671e0ee7` | output-path protection | M REVIEW_NOTES_2026-10.md, M scripts/real_credit_eval.py, M tests/test_real_credit_eval.py |
| 5 | `7027f19182dbdafcbd214fbd474abd6bd72c4c73` | measured real default-risk results | M README.md, M REVIEW_NOTES_2026-10.md, A results/real_{taiwan_default,taiwan_default_noprotected,south_german_default}_v1.json, A splits/{taiwan,south_german}_split_v1.json |
| 6 | documentation commit after `7027f19` | handoff, status and reproduction-path corrections | M README.md, M REVIEW_NOTES_2026-10.md |

**Tests and checks**

| When | What | Result |
|---|---|---|
| 2026-10-24, base `d251f7e` | `pytest -q tests` | 58 passed |
| 2026-10-24, tree committed as `2abb01f` | same | 61 passed |
| 2026-10-24, tree committed as `b9ca72a` | same | 74 passed |
| 2026-10-25, tree committed as `f358c32` | same | 91 passed |
| 2026-10-25, tree committed as `fcf1595` | same | 98 passed (33 s) |
| 2026-10-25, tree committed as `7027f19` | same | 98 passed (36 s) |
| independent review at `7027f19` | same | 98 passed |
| newly executed for this handoff (no code changed since `7027f19`) | `git diff --check d251f7e..HEAD`; `py_compile` of the 5 project Python files; `uv lock --check` | clean; ok; lockfile consistent |

No linter (ruff, flake8) is in the project lockfile and none was run at any stage. Tests were not
rerun for this documentation-only commit.

**Evidence files (SHA-256)**

| File | SHA-256 |
|---|---|
| `data/synthetic_pairs_v1.csv` (unchanged) | `dbfb1a38c4ef018186db6f95bfa1aec18e39eb71e913af6b8c186b87781be9b2` |
| `results/raw_baseline_grouped_cv_v1.json` (unchanged) | `8fc12cc70b804e72eea776bb46cc113d8f53831eb3166b6c1bb0f3a7dd3328cf` |
| `results/raw_baseline_grouped_cv_v2.json` | `ec2b8d8def84dd02991b017a3bb97fc8f863774f11b1a3e01cabc6dfd0a38fd1` |
| `splits/taiwan_split_v1.json` | `425c2431402797c046a2491c4a30b2ec0dbba38082c3eaf48bd682f7076b0049` |
| `splits/south_german_split_v1.json` | `5a757bfc98dc2bf5b5ac0c7b02c255e909c7336f0da71f46225340663b328c8f` |
| `results/real_taiwan_default_v1.json` | `03610fea5147c731275538d67575d4396276d28d09e2e2c971003e5aaf984df1` |
| `results/real_taiwan_default_noprotected_v1.json` | `ffb9b5d6a50e369c262b31b6c4365649cb8d2421a2f1123e5f2bcae5b79778f8` |
| `results/real_south_german_default_v1.json` | `5f727a55ec8aab775a6dcebc23f2c84b50d61fe6fa35dd806765f1ebe1b09f96` |
| `uv.lock` | `db983318ae1dde480556278fdd03a3ddc548b679ec0be57a1b8a2020affec03c` |
| `pyproject.toml` | `8490b44a08e299ab987bb1880441b2ab3d76cc00a9fcd389b05b58f7fa1c2dab` |

**Pinned datasets** (source data not committed; hashes enforced by `scripts/real_credit_eval.py`)

| | Default of Credit Card Clients | South German Credit |
|---|---|---|
| Source URL | `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip` | `https://archive.ics.uci.edu/static/public/522/south+german+credit.zip` |
| DOI / citation | 10.24432/C55S3H; Yeh and Lien (2009), Expert Systems with Applications | 10.24432/C5X89F; Groemping (2019), Beuth Report 4/2019 |
| Licence (UCI page, checked 2026-10-24) | CC BY 4.0 | CC BY 4.0 |
| Zip SHA-256 | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` | `0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551` |
| Member | `default of credit card clients.xls` | `SouthGermanCredit.asc` |
| Member SHA-256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` | `5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f` |
| Rows / positives | 30,000 / 6,636 | 1,000 / 300 |
| Cached copy used | session scratchpad `.../scratchpad/p03/raw/taiwan/src.zip` | `.../scratchpad/p03/raw/sgc/src.zip` |

The scratchpad is session-scoped
(`/private/tmp/claude-501/-Users-adebanjiadelowo/dab1f895-287b-4dad-b507-8ada9c61f68a/scratchpad/p03/raw/`)
and may not survive; re-download from the URLs above, and the script rejects any file whose hash
differs.

**Offline tests** (no network, GPU or `xlrd` needed):

```bash
cd 03-bank-customer-risk-engine
uv sync --locked
OMP_NUM_THREADS=2 nice -n 10 uv run --locked pytest -q tests
```

**CPU reproduction** (writes only to new temporary directories; committed splits are loaded, never
rewritten; committed results are never overwritten):

```bash
cd 03-bank-customer-risk-engine
uv sync --locked --extra data
export OMP_NUM_THREADS=2
D=$(mktemp -d); OUT=$(mktemp -d)
curl -4 -L -o "$D/taiwan.zip" "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
curl -4 -L -o "$D/south_german.zip" "https://archive.ics.uci.edu/static/public/522/south+german+credit.zip"
# synthetic approval task
nice -n 10 uv run --locked python scripts/make_synthetic_dataset.py --output "$OUT/synthetic_pairs.csv"
cmp "$OUT/synthetic_pairs.csv" data/synthetic_pairs_v1.csv
nice -n 10 uv run --locked python raw_feature_baseline.py --csv data/synthetic_pairs_v1.csv \
    --target approved --group customer_id --exclude default_prob adj_rate client_idx txn_idx \
    transaction_id product_id --cv-repeats 10 --bootstrap 1000 \
    --output "$OUT/raw_baseline_grouped_cv.json"
# real default-risk task (separate)
nice -n 10 uv run --locked python scripts/real_credit_eval.py --dataset taiwan \
    --source "$D/taiwan.zip" --manifest splits/taiwan_split_v1.json --output "$OUT/real_taiwan_default.json"
nice -n 10 uv run --locked python scripts/real_credit_eval.py --dataset taiwan --drop-protected \
    --source "$D/taiwan.zip" --manifest splits/taiwan_split_v1.json \
    --output "$OUT/real_taiwan_default_noprotected.json"
nice -n 10 uv run --locked python scripts/real_credit_eval.py --dataset south_german \
    --source "$D/south_german.zip" --manifest splits/south_german_split_v1.json \
    --output "$OUT/real_south_german_default.json"
# compare each new JSON with results/<name>_v1.json (or _v2 for the synthetic file)
```

Observed cost on this machine (load average ~18 from other sessions): about 2 min for the
synthetic run, 20 s for South German, about 61 s per Taiwan run, peak RSS < 240 MB.
Reproducibility evidence: synthetic v1 reproduced exactly; South German rerun identical. The
Taiwan runs have not been independently rerun.

**Remaining scientific limitations**

- Two separate tasks. Synthetic approval: labels are a threshold rule, so high scores show rule
  recovery and the embedding-versus-raw comparison, not credit-risk performance. Real default
  risk: default among granted credit only, so it neither validates approval decisions nor the
  embedding pipeline, which was not run on these data.
- One frozen split per dataset; no repeated splits.
- Bootstrap intervals hold the fitted models fixed; they exclude refitting and
  hyperparameter-selection uncertainty.
- Several selected hyperparameters sit at grid edges; grids were not widened after test scoring.
- Taiwan target is a one-month default horizon from 2005; South German Credit is from 1973 to
  1975 with bad credits oversampled, so its probabilities reflect the sample.
- The protected-attribute ablation only shows score sensitivity; no fairness assessment and no
  deployment, monitoring or production validation.
- Weaker output protection in the synthetic tools: `raw_feature_baseline.py` only refuses an
  output equal to its input CSV, and `make_synthetic_dataset.py` has no output check and defaults
  to writing the committed `data/synthetic_pairs_v1.csv` (it verifies the regenerated data against
  the notebook outputs first, and regeneration is byte-identical). The documented commands pass
  temporary output paths. A later change could add the `real_credit_eval.py` guards. Non-blocking.
- The identifier regex in `raw_feature_baseline.py` misses camel-case and embedded ids
  (section 2); the real-data harness does not rely on it.

**Status**: ready for integration. Scientific validation is limited to the measured tasks and
protocols above.
