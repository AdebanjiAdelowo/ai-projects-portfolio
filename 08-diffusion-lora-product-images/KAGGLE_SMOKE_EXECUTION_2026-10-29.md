# Approved identity smoke: startup failed

The owner approved the bounded proposal in this chat. One private hosted attempt
was launched on 2026-10-29 with a 2,700-second server timeout and the T4 accelerator
request. It failed before the experiment worker was invoked. No SDXL download,
optimizer update or image generation occurred. No paid service was used, and no
training ran on the Mac.

## Evidence

- Private kernel: https://www.kaggle.com/code/adebanjiadelowo/diff08-identity-smoke-20261029
- Private input dataset: https://www.kaggle.com/datasets/adebanjiadelowo/diff08-identity-smoke-20261029-inputs
- Bundle: 2,651,048 bytes, SHA-256
  `be22ccfe34ce80e4cd8f05ee87085b6999605fcfcf929b2e80d551d207f9be90`.
- `results/identity_smoke_2026-10-29/execution_record.json` records the scope,
  failure, quota observations and log hash. `kaggle_startup.log` preserves the
  downloaded platform log unchanged.

The initial inline submission received HTTP 400 because Kaggle limits kernel
source to less than 1 MB; the status endpoint returned 404. No run was created by
that rejected submission. Uploading the approved bundle as a private dataset
allowed kernel version 1 to be accepted.

## Failure and correction

The hosted assertion at approximately 0.90 seconds expected one
`identity_bundle.zip`. Kaggle had expanded that file into the mounted dataset.
The wrapper stopped before invoking the worker. The builder now handles both
archive and expanded mounts, validates the pinned manifest and every file hash,
and refuses changed contents before staging. Four synthetic tests exercise both
mount forms, changed files, changed archives and existing destination protection.
This correction has not been uploaded or executed.

The log's system-library paths also show Python 3.13. The project lock supports
Python 3.11 and 3.12, so the existing worker would refuse this host even after the
mount correction. No exact Python patch version, torch version or actual GPU
model was collected in this failed attempt. Do not infer them from older jobs.

Adapter-only checkpoint hooks were added before submission to avoid saving the
frozen SDXL base repeatedly. A tiny real CPU adapter save/restore passed exactly,
without optimizer updates or model downloads. Four additional synthetic hook
tests passed. The project suite now gives **94 passed, 2 skipped** in the root
CPU environment, excluding the training smoke test; the separate real adapter
test gives **1 passed** in the existing Project 08 torch environment. CI lint and
`git diff --check` pass. These checks do not establish hosted SDXL compatibility.

## Remaining decision

No retry was launched, honoring the proposal's no-automatic-retry policy. Before
another attempt, either select and verify an available Kaggle image with a
project-supported interpreter, or validate a separate Python 3.13 CUDA overlay
and record its lock without silently changing the existing project environment.
Then obtain approval for another bounded attempt with the same $0 limit.

Quota displayed 8.34 hours used and 21.66 remaining both before and after. Those
rounded values do not prove the failed allocation consumed no quota. Source
photos, the private dataset, failed evidence, caches and all other sessions were
left intact. Nothing was pushed to GitHub.
