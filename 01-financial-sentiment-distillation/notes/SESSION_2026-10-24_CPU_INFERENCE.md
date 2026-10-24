# FIN-01 session notes: CPU inference and deployment evaluation (2026-10-24)

Branch `review/project-01`, based on `origin/audit/nine-projects-2026-10` at `d251f7e`.
Scope: reproduce committed scores, verify artifact integrity, inventory checkpoints,
prepare a matched teacher / KD / CE CPU benchmark, and test quantization with
measured accuracy checks. No training was run and no checkpoint or variant was
chosen using test or external scores.

Previously measured results (`docs/audits/FIN01_RESULTS_2026-10-20.md`,
`docs/audits/FIN01_KD_VS_CE_RESULTS_2026-10-22.md`) are unchanged. Everything below
is labelled as new evidence from this session.

## 1. Reproduction of committed scores (new evidence, no model needed)

| Check | Result |
|---|---|
| `pytest tests` (31 pre-existing tests) | 31 passed |
| `scripts/verify_ablation.py` on the committed summary and compact predictions | `verified`; 453 test, 2,388 external examples; external macro-F1 KD 0.659459, CE 0.662625, paired delta -0.003166, SD 0.008089, 95% seed CI [-0.023261, +0.016929] |
| SHA-256 of the 15 files in `results/kd_vs_ce_2026-10-22/evidence_manifest.json` | 15/15 match, none missing |
| Local files vs `remote_artifact_manifest.json` (Kaggle output hashes) | 10/10 overlapping files match |
| `results/fin01_full_2fbda19/` vs its Kaggle `artifact_manifest.json` | 5/6 match; `pip_freeze.txt` differs (see below) |
| Pinned data: `FinancialPhraseBank-v1.0.zip`, `sent_valid.csv` | SHA-256 equal to `gpu_jobs/fetch_data.sh` and to the hashes recorded in `fin01_report.json` |

`pip_freeze.txt` explanation: the remote file (18,034 bytes, SHA-256 `0dc3a9a3…`, re-downloaded
from the kernel output) differs from the committed copy (17,082 bytes) only by eight removed
direct-URL requirement lines (`cucim-cu12 @ https://…`, `google-colab @ file:///…`,
`learntools @ git+…`, etc.). All other lines are identical. The committed copy is a sanitised
copy, not a corruption, but it is not byte-identical to the manifest entry.

## 2. Checkpoint inventory

| Model | Where | Size | Integrity reference |
|---|---|---|---|
| Teacher `ProsusAI/finbert@4556d13` | local HF cache (`pytorch_model.bin`) | ~418 MB | pinned revision |
| Full-run KD student (seed 42, = ablation `seed42_kd` scores) | Kaggle kernel output `adebanjiadelowo/fin01-full-2fbda19`, `runs/FIN-01/2fbda19-full/best_student/` | 352,901,580 B | SHA-256 `780b9b1e5f3372d2fbf327d7f40ebe901d7478558b997c7139e393ac7ff1ef78` in the committed manifest |
| Ablation students `seed{42,43,44}_{kd,ce}` | Kaggle kernel output `adebanjiadelowo/fin01-kd-vs-ce-e17a61a`, `ablation_results/<run>/best_student/` | ~353 MB each, ~2.1 GB total | **no weight hash recorded**: the kernel manifest hashes only `*.json` (`gpu_jobs/kaggle_ablation.py:110-111`). Integrity can only be checked functionally, by reproducing the committed per-example predictions |
| `last_epoch.pt` (optimizer state) in each run | Kaggle outputs | ~1.06 GB each | not needed for inference; do not download |
| `.venv/fin01-smoke/{kd,ce}` in `~/ai-portfolio-review-20261021-checkout` | another checkout | 353 MB each | smoke-test runs on truncated data; **not** valid for evaluation, not used |

The Kaggle file listing (`kaggle kernels files`) confirmed `model.safetensors` is present in
both kernels' outputs on 2026-10-24.

## 3. CPU benchmark tooling (new)

- `scripts/cpu_benchmark.py`: scores any set of models (local dirs or pinned hub ids) on the
  frozen split-seed-42 validation (182) and test (453) splits and the external tweets (2,388),
  as fp32 and PyTorch dynamic int8 (`nn.Linear` only). It reuses `distill.py` data loading,
  splitting and prediction code, so preprocessing is identical to training.
- Reference check: fp32 CPU predictions are compared one-to-one with the committed GPU
  predictions (`compact_predictions.json.gz`); this is the functional integrity check for the
  ablation checkpoints, which have no weight hash.
- Acceptance rule for a compressed variant, frozen in code before any measurement
  (`MAX_VALIDATION_MACRO_F1_DROP = 0.01`, `MIN_VALIDATION_AGREEMENT = 0.98`), decided on
  **validation only**. Test and external deltas are reported descriptively.
- Latency: end-to-end including tokenisation, warm-up first, rotated order across rounds,
  median ms/sample at batch 1 and 32, fixed thread count.
- `tests/test_cpu_benchmark.py`: offline tests (tiny random BERT built from a config,
  synthetic PhraseBank zip). Model-level tests skip when torch/transformers are absent, as in
  the root CI lock.

### 3a. Hardening (2026-10-25)

- fp32 is always computed first, whatever the `--variants` order. Before this change,
  `--variants int8-dynamic fp32` crashed (`TypeError: 'NoneType' object is not subscriptable`).
- Checkpoint verification fails explicitly:
  - With `--reference-predictions`, every `--model` name must have a reference run
    (`teacher` uses the shared teacher column, which must be identical across runs). This is
    checked before any model loads; a missing run exits with code 2 and writes nothing.
  - Reference IDs must be exactly `test00000…` / `ext00000…` in order (no gaps, duplicates or
    reordering), labels must match the regenerated split, and every reference split must be
    evaluated (for example, `--external-csv` is required when the reference has external
    rows). Any violation exits with code 2 and writes nothing.
  - Any fp32 prediction disagreement sets `verified: false` and lists `disagreeing_ids`. The
    report is still written for diagnosis, with `status: "reference_verification_failed"`,
    latency is skipped and the exit code is 1.
- `--max-eval-examples` runs have `status: "smoke"` and a `smoke` block warning that the scores
  must not be cited. Reference checks in smoke runs compare a prefix and record
  `smoke_prefix_only: true`. Latency texts now always come from the full test split; before,
  a smoke run timed only the truncated texts.
- 21 benchmark tests, 52 in total for the project. Run against the previous script, 18 of the
  21 fail, so they cover the old behaviour.

Follow-up (2026-10-25): required reference coverage and preflight.

- Every reference run must be a non-empty mapping with exactly the `test` and `external`
  splits, each a non-empty list. Validation has no committed reference, so a `validation`
  (or any other) split is rejected. For `teacher`, every run in the reference must meet this,
  as well as having identical teacher columns. Previously an empty run (`{}`) passed with
  `verified: true` and no splits checked.
- `--reference-predictions` now requires `--external-csv`.
- Coverage, row counts, IDs, order and labels are checked against the regenerated splits
  before any model is loaded (exit code 2, nothing written). Only the prediction comparison
  happens after inference.
- Smoke runs keep prefix behaviour: the first n reference rows must match exactly, both
  required splits must still be evaluated, and a reference shorter than n is rejected.
- Tests: 89 in the project, 58 in `tests/test_cpu_benchmark.py`. CLI rejection tests use model
  specs that cannot be loaded offline, so exit code 2 shows the check ran before loading.
  Against the previous script 18 of the 20 CLI rejection cases fail; the 2 that pass are the
  teacher case with a structurally different sibling run (smoke and full), which the earlier
  consistency check already caught.
- The committed reference (`results/kd_vs_ce_2026-10-22/compact_predictions.json.gz`) passes
  the new structure checks for `teacher` and all six runs (453 test, 2,388 external rows each),
  so the existing evidence is unaffected.

Status of the existing evidence: `results/cpu_2026-10-24/teacher_accuracy.json` (code `96b5a31`)
is unchanged. It predates the ID check and the `verified` field, but it meets the new rule:
labels were already checked against the regenerated splits, it recorded 0 disagreements on all
453 test and 2,388 external examples, and an offline check on 2026-10-25 confirmed the
committed reference IDs are contiguous and ordered for the teacher and all six runs, with an
identical teacher column. No inference was rerun.
- Project environment: `pyproject.toml` + `uv.lock` (Python 3.12, torch 2.14.1,
  transformers 5.19.0, scikit-learn 1.9.1). `.venv` is about 814 MB, installed from the shared
  uv cache without new downloads.

## 4. Measured CPU results (new evidence)

File: `results/cpu_2026-10-24/teacher_accuracy.json` (scores and environment only, no text).
Code commit `96b5a31`, Apple M3 Pro, macOS 26.6.2, Python 3.12.2, torch 2.14.1,
transformers 5.19.0, 2 threads, `HF_HUB_OFFLINE=1`. An earlier run of the same inputs from
uncommitted code gave identical scores. Only the teacher is local, so the students are pending
(section 5).

### 4a. Teacher fp32 on CPU reproduces the committed GPU predictions exactly

| Split | n | Agreement with committed T4 predictions | CPU accuracy / macro-F1 | Committed |
|---|---|---|---|---|
| PhraseBank test | 453 | 453/453 (1.000) | 0.9757 / 0.9646 | 0.9757 / 0.9646 |
| External tweets | 2,388 | 2,388/2,388 (1.000) | 0.7253 / 0.6682 | 0.7253 / 0.6682 |

The CPU/GPU difference in floating-point arithmetic did not flip any argmax prediction.
Validation (n=182, not in the committed predictions): 0.9725 / 0.9634.

### 4b. Teacher dynamic int8: rejected by the frozen validation rule

| Split | fp32 macro-F1 | int8 macro-F1 | Delta | int8 accuracy delta | Agreement with fp32 |
|---|---|---|---|---|---|
| Validation (decision) | 0.9634 | 0.9746 | +0.0112 | 0.0000 | **0.9725** (< 0.98) |
| Test (descriptive) | 0.9646 | 0.9458 | -0.0187 | -0.0177 | 0.9713 |
| External (descriptive) | 0.6682 | 0.6613 | -0.0069 | +0.0209 | 0.8417 |

Serialized state dict: 417.7 MB fp32, 173.1 MB int8 (-59%). **Decision (validation only):
not accepted**, because agreement with fp32 is below 0.98. The validation macro-F1 rise does
not offset this, since it reflects 5 changed predictions out of 182.

Descriptive observations, not used for the decision:
- On the external tweets int8 changes 15.8% of predictions. Its higher accuracy comes from
  predicting the majority class (neutral) more often: neutral recall rises from 0.756 to 0.848
  and negative recall falls from 0.761 to 0.501. Macro-F1 falls, so this is a behaviour shift,
  not an improvement.
- Naive whole-model dynamic int8 (every `nn.Linear`, per-tensor, qnnpack) is therefore not a
  safe deployment default for FinBERT here. Whether the 9-layer students behave the same way is
  untested until their checkpoints are retrieved.
- Possible next variants, each subject to the same validation-only rule: excluding the
  classifier head and/or the attention output projections from quantization, per-channel
  weights, or fp16/bf16 weights. None was tried here to avoid searching variants after seeing
  test results; a variant list should be fixed first.

## 5. Pending (needs approval or a quiet machine)

### 5a. Checkpoint retrieval: needs approval (~2.1 GB, over the 500 MB threshold)

Disk free at session start: 36 GiB, falling to 28 GiB during the session from other sessions'
activity. The benchmark keeps every model and variant resident for the latency rounds: about
0.42 GB (teacher fp32) + 0.17 GB (teacher int8) + 6 x (0.34 + ~0.15) GB for the students, so
roughly 3.5-4 GB RAM for the full seven-model run with int8; about 1.6 GB for teacher +
`seed42_kd` + `seed42_ce`. Machine RAM is 18 GB.

Exact retrieval commands, from the project directory (downloads only `best_student` weights and
configs, never `last_epoch.pt`):

```bash
# KD seed 42 from the full run (has a committed SHA-256), ~353 MB
kaggle kernels output adebanjiadelowo/fin01-full-2fbda19 -p checkpoints/full_2fbda19 \
  --file-pattern 'best_student/(model\.safetensors|config\.json|tokenizer\.json|tokenizer_config\.json)$'
shasum -a 256 checkpoints/full_2fbda19/runs/FIN-01/2fbda19-full/best_student/model.safetensors
# expect 780b9b1e5f3372d2fbf327d7f40ebe901d7478558b997c7139e393ac7ff1ef78

# Six ablation students, ~2.1 GB
for run in seed42_kd seed42_ce seed43_kd seed43_ce seed44_kd seed44_ce; do
  kaggle kernels output adebanjiadelowo/fin01-kd-vs-ce-e17a61a -p checkpoints/ablation \
    --file-pattern "ablation_results/${run}/best_student/(model\.safetensors|config\.json|tokenizer\.json|tokenizer_config\.json)$"
done
```

`checkpoints/` is gitignored in this project. The minimum useful set for a matched
teacher / KD / CE comparison is `seed42_kd` and `seed42_ce` (~706 MB); the full three-seed set
gives seed variation for quantization fidelity.

### 5b. Accuracy and fidelity on the students (after retrieval)

```bash
HF_HUB_OFFLINE=1 uv run python scripts/cpu_benchmark.py \
  --phrasebank-zip data/FinancialPhraseBank-v1.0.zip --external-csv data/sent_valid.csv \
  --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 \
  $(for r in seed42_kd seed42_ce seed43_kd seed43_ce seed44_kd seed44_ce; do \
      printf -- '--model %s=checkpoints/ablation/ablation_results/%s/best_student ' $r $r; done) \
  --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz \
  --variants fp32 int8-dynamic --threads 2 --skip-latency \
  --output outputs/cpu_students_accuracy.json
```

### 5c. Latency: PENDING, machine too busy

At measurement time the 1-minute load average was ~102 on 11 cores (5 P + 6 E, Apple M3 Pro),
from other sessions' processes. Latency taken then would not be reproducible, so none is
reported. Run when `sysctl -n vm.loadavg` is below ~2:

```bash
HF_HUB_OFFLINE=1 uv run python scripts/cpu_benchmark.py \
  --phrasebank-zip data/FinancialPhraseBank-v1.0.zip \
  --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 \
  --model seed42_kd=checkpoints/ablation/ablation_results/seed42_kd/best_student \
  --model seed42_ce=checkpoints/ablation/ablation_results/seed42_ce/best_student \
  --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz \
  --external-csv data/sent_valid.csv \
  --variants fp32 int8-dynamic --threads 4 --repeats 7 \
  --output outputs/cpu_latency.json
```

(Corrected 2026-10-25: an earlier version used `--max-eval-examples 1`, which would have
timed one sentence and is now labelled a smoke run. The full accuracy pass is kept so that
latency is reported only for verified checkpoints.)

KD and CE students have identical architecture, so their latency should match. Running both
is a control for measurement noise, not a test of KD.

### 5d. ONNX export: not started

Requires `onnx` and `onnxruntime` (not in the uv cache, about 20-40 MB). Same acceptance rule
and validation-only decision would apply. Not attempted this session.

## 6. Proposed shared-infrastructure changes (for an integration session)

1. **Hash checkpoint weights in the ablation kernel manifest.** `gpu_jobs/kaggle_ablation.py`
   line 111 only hashes `*.json`, so the six ablation checkpoints have no recorded weight hash.
   Proposed patch for future runs (the existing outputs cannot be re-hashed remotely):

   ```diff
   -                     for p in [*META.glob('*.json'), *OUT.rglob('*.json')] if p.is_file()}
   +                     for p in [*META.glob('*.json'), *OUT.rglob('*.json'),
   +                               *OUT.rglob('best_student/*.safetensors')] if p.is_file()}
   ```

2. **Root CI does not install torch/transformers** (`.github/workflows/audit-cpu-requirements.lock.txt`),
   so `tests/test_cpu_benchmark.py` model-level tests skip there; the pure-logic tests run.
   Optional: a separate CPU job using this project's `uv.lock`
   (`cd 01-financial-sentiment-distillation && uv sync --group dev && uv run pytest tests`).
3. **Original checkout git metadata.** `~/Documents/GitHub/ai-projects-portfolio/.git/refs/heads/main 2`
   (and `.git/gk/config 2`) look like Finder/iCloud duplicate files (dated 2026-09-28).
   `refs/heads/main 2` holds commit `d089a5f`, which exists, but the name with a space is not a
   valid ref, so `git fetch` fails in every worktree with
   `fatal: bad object refs/heads/main 2`. Not touched by this session; the owner should decide
   whether to remove it. The remote audit branch was confirmed equal to the local ref with
   `git ls-remote`.
