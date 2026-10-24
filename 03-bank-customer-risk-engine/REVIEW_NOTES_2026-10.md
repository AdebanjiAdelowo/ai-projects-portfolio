# Project 03 review notes (branch `review/project-03`, 2026-10-24)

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
| Identifier exclusion | Regex `(^|_)(id\|idx\|index)$` catches `ID`, `customer_id`, `client_idx` but not `CustomerID`, `SK_ID_CURR`, `uuid`, `loan_number`. Widening it would flag ordinary columns (`paid`). | documented; real-data harness drops ids by explicit schema |
| Calibration reference | `majority` (`most_frequent`) outputs hard 0/1 probabilities, so its Brier/ECE (0.334) is its error rate and overstates every model's calibration gain. | added `prior` baseline: Brier 0.222, ECE 0.000 |
| Uncertainty | "± std over 10 fold seeds" reuses the same 500 rows; it measures partition variance only (e.g. logistic ROC-AUC ±0.003). | added customer cluster-bootstrap 95% CI: logistic ROC-AUC [0.913, 0.963] |
| No-information ranking | Per-fold base rates differ slightly, which gave the prior a spurious OOF ROC-AUC (~0.38-0.54 in a test). | ROC-AUC = n/a, AP = prevalence for `majority`/`prior` |
| ECE | Equal-width 10 bins on 500 rows; noisy, no reliability diagram. | documented |
| Target | Synthetic labels are a threshold rule on the inputs; tree models near 0.98 balanced accuracy is expected and is not credit-risk evidence. | unchanged; README already says so |

New result file: `results/raw_baseline_grouped_cv_v2.json` (v1 kept; every v1 model score identical).

## 3. Real credit datasets: provenance and suitability (inspected, NOT yet evaluated)

Both downloaded from UCI into the session scratchpad only (not committed). Licence from the UCI
dataset pages on 2026-10-24.

| | Default of Credit Card Clients (Taiwan) | South German Credit | Statlog Australian |
|---|---|---|---|
| UCI id / DOI | 350 / 10.24432/C55S3H | 522 / 10.24432/C5X89F | 143 / 10.24432/C59012 |
| Licence | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 |
| Source / citation | Yeh & Lien (2009), *Expert Syst. Appl.* | Groemping (2019), Beuth Report 4/2019, correcting Statlog German | Quinlan |
| Zip SHA-256 | `56c885f8…727602` (5.5 MB) | `0b40d40e…584551` (13 KB) | not downloaded |
| Rows / positives | 30,000 / 6,636 default (22.1%) | 1,000 / 300 bad (30%, oversampled) | 690 |
| Target meaning | Default payment in Oct 2005 (behavioural, 1-month horizon; exact delinquency rule not specified) | Credit contract not complied with ("bad") | Approval class, meaning undocumented |
| Measures | **Default risk of existing card holders** (behaviour score) | **Default risk of granted loans** (application score) | Approval decision, but anonymised |
| Feature timing | Limit, demographics, Apr-Sep 2005 bills/payments/delay status: all before the target month | Application-time attributes (account status, history, purpose, amount, duration, ...) | unknown (symbols) |
| Grouping ids | `ID` unique per row (one row per client); 56 feature-identical rows (35 with same target) | none; 0 duplicate rows | none |
| Data issues | Undocumented codes: EDUCATION 0/5/6, MARRIAGE 0, PAY_* -2 and 0 | Bad credits oversampled ~6x vs population; 1973-1975 | attributes meaningless symbols |
| Protected attributes | SEX, MARRIAGE, AGE | personal_status_sex, age, foreign_worker | unknown |
| Verdict | **Recommended primary** | **Recommended secondary** (small, application-time) | rejected: target meaning unverifiable |

Key point for the target decision: **neither real dataset contains approval decisions.** Both record
whether credit that *was granted* was repaid, so they measure default risk on an
already-approved population (selection bias: rejected applicants are absent). The project's
current target, `approved`, is a synthetic rule. Evaluating on these datasets means adding a
**default-prediction** task alongside the synthetic approval demo, not validating the approval
model. Embedding models cannot be run on them without new text templates (out of scope for CPU
and not requested).

Not considered: Kaggle "Give Me Some Credit" and Home Credit (competition rules restrict use),
Lending Club (licence unclear, large).

## 4. Prepared, awaiting approval: `scripts/real_credit_eval.py`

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

Commands once approved (D = directory holding the two UCI zips; CPU, est. < 5 min for Taiwan):

```bash
curl -4 -L -o D/taiwan.zip "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
curl -4 -L -o D/south_german.zip "https://archive.ics.uci.edu/static/public/522/south+german+credit.zip"
uv run python scripts/real_credit_eval.py --dataset taiwan --source D/taiwan.zip \
    --manifest splits/taiwan_split_v1.json --output results/real_taiwan_default_v1.json
uv run python scripts/real_credit_eval.py --dataset taiwan --source D/taiwan.zip --drop-protected \
    --manifest splits/taiwan_split_v1.json --output results/real_taiwan_default_noprotected_v1.json
uv run python scripts/real_credit_eval.py --dataset south_german --source D/south_german.zip \
    --manifest splits/south_german_split_v1.json --output results/real_south_german_default_v1.json
```

Status: **MEASURED 2026-10-25** after owner approval (default-risk task, labelled separately from
the synthetic approval task). Run from commit `fcf1595` with the cached, SHA-verified UCI zips;
`OMP_NUM_THREADS=2`, `nice -n 10` (machine load average ~18 from other sessions); wall time 20 s
(South German) and ~61 s per Taiwan run, peak RSS < 240 MB. No GPU, no paid services.

| File | SHA-256 |
|---|---|
| `splits/taiwan_split_v1.json` | `425c2431…b0049` |
| `splits/south_german_split_v1.json` | `5a757bfc…28c8f` |
| `results/real_taiwan_default_v1.json` | `03610fea…9df1` |
| `results/real_taiwan_default_noprotected_v1.json` | `ffb9b5d6…78f8` |
| `results/real_south_german_default_v1.json` | `5f727a55…6f96` |

Test-set results (95% bootstrap CI conditional on the fitted models):

| Dataset | Prior Brier | Logistic ROC-AUC / Brier | HistGBM ROC-AUC / Brier | Paired GBM - logistic ROC-AUC |
|---|---|---|---|---|
| Taiwan (6,000 test rows) | 0.172 | 0.723 [0.705, 0.741] / 0.147 | 0.771 [0.755, 0.786] / 0.136 | +0.048 [0.036, 0.059] |
| Taiwan, no sex/marriage/age | 0.172 | 0.722 [0.705, 0.740] / 0.147 | 0.769 [0.753, 0.783] / 0.136 | +0.047 [0.035, 0.059] |
| South German (200 test rows) | 0.210 | 0.737 [0.665, 0.810] / 0.183 | 0.727 [0.652, 0.795] / 0.193 | -0.010 [-0.051, 0.030] |

Checks: rerunning South German from the frozen manifest into a scratch output gave an identical
JSON; manifests were byte-identical before and after; 0 unseen categories in validation/test.

Caveats: selected settings at grid edges (Taiwan HistGBM: smallest learning rate, leaf count and
min leaf; Taiwan no-protected logistic C = 10, the largest; South German HistGBM min leaf 100, the
largest). Grids were not widened after test scoring, to avoid test-influenced retuning; a wider
grid would need a new versioned run and should be justified on validation only. Single split;
intervals exclude refit/selection variance; no fairness assessment; Taiwan target is a one-month
horizon; South German probabilities reflect a bad-oversampled sample.

## 5. Proposed shared-infrastructure changes (not made here)

- `docs/audits/DATASETS_AND_LEAKAGE.md`: add rows for UCI 350 and 522 once evaluated (licence,
  SHA-256 as above, "not committed", split manifests).
- `docs/audits/ISSUES_2026-10-20.md` L6: append "real default-risk evaluation prepared
  (`scripts/real_credit_eval.py`), pending approval".
- CI: no change needed; `03-bank-customer-risk-engine/tests` is already collected and the new tests
  need no network, GPU or `xlrd`. Project 03 tests now take about 2 minutes on this machine.
- Main checkout: Git ref `refs/heads/main 2` (a Finder/iCloud duplicate) makes `git fetch` fail
  with "bad object". `git ls-remote` confirmed the base branch was current. Fix once in the
  original checkout (owner action): inspect `.git/refs/heads/main 2` and remove it if it duplicates
  `main`.
