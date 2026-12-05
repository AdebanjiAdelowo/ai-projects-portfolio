# FIN-01 session notes: CPU inference and deployment evaluation (2026-10-24)

Branch `review/project-01`, based on `origin/audit/nine-projects-2026-10` at `d251f7e`.
Scope: reproduce committed scores, verify artifact integrity, inventory checkpoints,
prepare a matched teacher / KD / CE CPU benchmark, and test quantization with
measured accuracy checks. No training was run and no checkpoint or variant was
chosen using test or external scores.

Previously measured results (`docs/audits/FIN01_RESULTS_2026-10-20.md`,
`docs/audits/FIN01_KD_VS_CE_RESULTS_2026-10-22.md`) are unchanged. Everything below
is labelled as new evidence from this session.

## Status summary

| Item | Status | Evidence |
|---|---|---|
| GPU KD vs ordinary fine-tuning (CE), 3 matched seeds, T4 | **Complete (earlier session).** External macro-F1 KD 0.6595 vs CE 0.6626, paired delta -0.0032, 95% seed interval [-0.0233, +0.0169]. No KD advantage was demonstrated. This is **not** evidence of equivalence: the interval allows modest differences either way. | `docs/audits/FIN01_KD_VS_CE_RESULTS_2026-10-22.md`; re-verified from committed artifacts in section 1 |
| Teacher fp32, CPU vs committed GPU predictions | **Measured.** 453/453 test and 2,388/2,388 external predictions agree. | section 4a |
| Teacher dynamic int8 | **Rejected** by the validation-only rule fixed before measurement (agreement with fp32 0.9725 < 0.98). | section 4b |
| Student (KD/CE) CPU accuracy and reference verification | **PENDING**: checkpoints not downloaded (needs approval). | section 5 |
| Student quantization | **PENDING**, same dependency. | section 5 |
| Latency, teacher and students | **PENDING**: shared machine too busy; also needs the student checkpoints. | section 5c |

What prediction agreement does and does not show: matching the committed per-example
predictions verifies **behavioural reproduction on the evaluated examples** (test and external
splits) under this code and environment. It does **not** establish byte-identical checkpoint
provenance. Different weights could give the same argmax on every evaluated example, and the
six ablation checkpoints have no recorded weight hash. Only the full-run seed-42 KD
checkpoint can be checked byte-for-byte, against its committed SHA-256 (section 2).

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
| Ablation students `seed{42,43,44}_{kd,ce}` | Kaggle kernel output `adebanjiadelowo/fin01-kd-vs-ce-e17a61a`, `ablation_results/<run>/best_student/` | ~353 MB each, ~2.1 GB total | **no weight hash recorded**: the kernel manifest hashes only `*.json` (`gpu_jobs/kaggle_ablation.py:110-111`). They can only be checked behaviourally, by reproducing the committed per-example predictions; that does not prove byte-identical provenance |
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
  predictions (`compact_predictions.json.gz`). For the ablation checkpoints, which have no
  weight hash, this is the only available check. It verifies behaviour on the evaluated
  examples, not byte-identical weights.
- Acceptance rule for a compressed variant, frozen in code before any measurement
  (`MAX_VALIDATION_MACRO_F1_DROP = 0.01`, `MIN_VALIDATION_AGREEMENT = 0.98`), decided on
  **validation only**. Test and external deltas are reported descriptively.
- Latency: end-to-end including tokenisation, warm-up first, rotated order across rounds,
  median ms/sample at batch 1 and 32, fixed thread count.
- `tests/test_cpu_benchmark.py`: offline tests (tiny random BERT built from a config,
  synthetic PhraseBank zip). Model-level tests skip when torch/transformers are absent, as in
  the root CI lock.
- Project environment: `pyproject.toml` + `uv.lock` (Python 3.12, torch 2.14.1,
  transformers 5.19.0, scikit-learn 1.9.1). `.venv` is about 814 MB, installed from the shared
  uv cache without new downloads. Run commands with `uv run --locked --offline` so the lockfile
  is enforced and nothing is resolved or downloaded.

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

## 4. Measured CPU results (new evidence)

File: `results/cpu_2026-10-24/teacher_accuracy.json` (scores and environment only, no text;
SHA-256 `f64b662f6607a94a3db41597e2d834732f080aecaea5a8eb47eae498d668a0cc`, unchanged since
commit `0fc8574`).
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

### 5a. Checkpoint retrieval: needs approval

Sizes from the committed manifests: each `best_student/model.safetensors` is
352,901,580 B (~353 MB), plus ~0.7 MB of config/tokenizer files.

| Set | Download | Approval |
|---|---|---|
| Minimum matched pair `seed42_kd` + `seed42_ce` | ~706 MB | required (over 500 MB) |
| All six ablation students | ~2.1 GB | required |
| Optional: full-run seed-42 KD (byte-checkable, ~353 MB) | ~353 MB | under threshold; only with the above |

Never download `last_epoch.pt` (optimizer state, ~1.06 GB per run). It is not needed for
inference. The patterns below match only `best_student/` weight, config and tokenizer files.
`checkpoints/` is gitignored in this project.

Required checks before downloading, from the project directory:

```bash
df -h ~                                   # need >= 5 GiB free after the download (36 -> 28 GiB seen during this session)
memory_pressure | tail -1                 # system-wide free memory percentage; want >= 25%
sysctl -n vm.loadavg                      # informational for downloads; gates latency (5c)
kaggle kernels files adebanjiadelowo/fin01-kd-vs-ce-e17a61a --page-size 200 | grep -c model.safetensors   # expect 6
```

Minimum matched pair (~706 MB):

```bash
for run in seed42_kd seed42_ce; do
  kaggle kernels output adebanjiadelowo/fin01-kd-vs-ce-e17a61a -p checkpoints/ablation \
    --file-pattern "ablation_results/${run}/best_student/(model\.safetensors|config\.json|tokenizer\.json|tokenizer_config\.json)$"
done
ls -l checkpoints/ablation/ablation_results/seed42_{kd,ce}/best_student/
# expect model.safetensors = 352901580 bytes in each; no last_epoch.pt anywhere under checkpoints/
find checkpoints -name 'last_epoch.pt'    # expect no output
shasum -a 256 checkpoints/ablation/ablation_results/seed42_{kd,ce}/best_student/model.safetensors
# no committed hash exists for these; record the values in the result notes
```

All six ablation students (~2.1 GB): the same loop over
`seed42_kd seed42_ce seed43_kd seed43_ce seed44_kd seed44_ce`.

Optional byte-level provenance check for KD seed 42 (~353 MB):

```bash
kaggle kernels output adebanjiadelowo/fin01-full-2fbda19 -p checkpoints/full_2fbda19 \
  --file-pattern 'best_student/(model\.safetensors|config\.json|tokenizer\.json|tokenizer_config\.json)$'
shasum -a 256 checkpoints/full_2fbda19/runs/FIN-01/2fbda19-full/best_student/model.safetensors
# expect 780b9b1e5f3372d2fbf327d7f40ebe901d7478558b997c7139e393ac7ff1ef78
```

The full-run and ablation `seed42_kd` checkpoints come from different kernels. Equal scores
are documented; equal bytes are not, so comparing the two hashes is informative but not
expected to match.

Expected runtime memory. These are **estimates** from the serialized sizes, not measurements;
peak RSS was not recorded in this session. The benchmark keeps every model and variant
resident until latency finishes:
- teacher fp32 ~0.42 GB + int8 ~0.17 GB;
- each student fp32 ~0.34 GB + int8 ~0.15 GB;
- plus an assumed ~1-1.5 GB for the Python process, tokenizers and activations.

That gives about 2.5-3 GB for teacher + `seed42_kd` + `seed42_ce`, and about 4.5-5 GB for
teacher + six students. Machine RAM is 18 GB. Wall-clock runtime was not recorded for the
teacher run (the machine was heavily loaded), so none is estimated. Prefix runs with
`/usr/bin/time -l` to record both elapsed time and peak RSS.

### 5b. Accuracy and reference verification on the students (after retrieval)

Prerequisites:
- the approved download is done and the checks above have been repeated;
- `data/` holds the pinned inputs: SHA-256 `0e1a06c4…89a6` for `FinancialPhraseBank-v1.0.zip`
  and `31ea8274…06de6` for `sent_valid.csv`. Both are already in this worktree's gitignored
  `data/`. Otherwise run `bash ../gpu_jobs/fetch_data.sh FIN-01 data`, which uses
  `sha256sum`; see `docs/audits/CPU_REPRODUCTION.md` for macOS.

`--skip-latency` means no timing is taken, and the `--output` path must not already exist.
Checked on 2026-10-25 without checkpoints: the command below exits 2 with
`Hub model 'checkpoints/…' must be pinned with @revision` and writes nothing, because a
missing local path is read as an unpinned hub id. That message means the download has not
been done; it does not trigger a network fetch.

Minimum matched pair, plus the teacher as a control:

```bash
HF_HUB_OFFLINE=1 /usr/bin/time -l uv run --locked --offline python scripts/cpu_benchmark.py \
  --phrasebank-zip data/FinancialPhraseBank-v1.0.zip --external-csv data/sent_valid.csv \
  --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 \
  --model seed42_kd=checkpoints/ablation/ablation_results/seed42_kd/best_student \
  --model seed42_ce=checkpoints/ablation/ablation_results/seed42_ce/best_student \
  --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz \
  --variants fp32 int8-dynamic --threads 2 --skip-latency \
  --output results/cpu_students/seed42_accuracy_$(date +%F).json
```

All six: add `--model seedNN_ARM=checkpoints/ablation/ablation_results/seedNN_ARM/best_student`
for `seed43_kd seed43_ce seed44_kd seed44_ce`, and write to a new output file.

Interpretation: exit 0 with `reference_verification.verified: true` means every fp32 CPU
prediction matched the committed GPU prediction on the test and external splits. Exit 1 with
`status: "reference_verification_failed"` lists `disagreeing_ids`; do not use that run's scores.
Exit 2 means a reference/input problem was found before any model loaded. int8 acceptance is
read only from the `accepted_on_validation` field.

### 5c. Latency: PENDING, machine too busy

At measurement time the 1-minute load average was ~102 on 11 cores (5 P + 6 E, Apple M3 Pro),
from other sessions' processes. Latency taken then would not be reproducible, so none is
reported. Required before running:
- `sysctl -n vm.loadavg` below ~2 for the 1- and 5-minute averages;
- `memory_pressure` free percentage at least 25%;
- no other sessions' Python jobs in `ps -Ao pcpu,comm -r | head`;
- laptop on mains power.

Run only after 5b has verified the same checkpoints:

```bash
HF_HUB_OFFLINE=1 /usr/bin/time -l uv run --locked --offline python scripts/cpu_benchmark.py \
  --phrasebank-zip data/FinancialPhraseBank-v1.0.zip --external-csv data/sent_valid.csv \
  --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 \
  --model seed42_kd=checkpoints/ablation/ablation_results/seed42_kd/best_student \
  --model seed42_ce=checkpoints/ablation/ablation_results/seed42_ce/best_student \
  --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz \
  --variants fp32 int8-dynamic --threads 4 --repeats 7 \
  --output results/cpu_students/seed42_latency_$(date +%F).json
```

This repeats the accuracy pass on purpose, so the run reports latency only if its own
reference verification passes. Latency is skipped and the exit code is 1 otherwise.

(Corrected 2026-10-25: an earlier version used `--max-eval-examples 1`, which would have
timed one sentence and is now labelled a smoke run.)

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

   **Applied at integration (2026-10-25, `34ad1e0` on `audit/nine-projects-2026-10`)** as
   `artifact_manifest()` in `gpu_jobs/kaggle_ablation.py`, with an offline regression test in
   `tests/test_ablation.py`. The test checks that `best_student/*.safetensors` is hashed and that
   `last_epoch.pt` and other `.safetensors` files are not. It affects future runs only; the
   2026-10-22 checkpoints still have no recorded weight hash.

2. **Root CI does not install torch/transformers** (`.github/workflows/audit-cpu-requirements.lock.txt`),
   so `tests/test_cpu_benchmark.py` model-level tests skip there. At integration (`5e628a1`) the
   21 reference preflight/rejection tests were made torch-free: torch is imported after all input
   checks and the synthetic-data fixture no longer builds a model. They now run in the root CI
   environment (137 passed, 8 skipped for the root, 01 and gpu_jobs suites, instead of 116 / 29).
   **Still optional and not applied:**
   Optional: a separate model-level CPU job using this project's `uv.lock`
   (`cd 01-financial-sentiment-distillation && uv sync --locked --group dev && HF_HUB_OFFLINE=1 uv run --locked pytest tests`).
   Needs about 0.8 GB of wheels per runner (torch CPU and transformers); no model downloads,
   because the tests build a tiny model from a config.
3. **Original checkout git metadata.** `~/Documents/GitHub/ai-projects-portfolio/.git/refs/heads/main 2`
   (and `.git/gk/config 2`) look like Finder/iCloud duplicate files (dated 2026-09-28).
   `refs/heads/main 2` holds commit `d089a5f`, which exists, but the name with a space is not a
   valid ref, so `git fetch` fails in every worktree with
   `fatal: bad object refs/heads/main 2`. Not touched by this session; the owner should decide
   whether to remove it. The remote audit branch was confirmed equal to the local ref with
   `git ls-remote`.
