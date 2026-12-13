# FIN-01: CPU inference and deployment evaluation (integrated 2026-10-25)

Integrated from `review/project-01` (reviewed HEAD `6392fb2704f032aed8e15934d07629d44e32aea9`,
cherry-picked as fast-forwards so the reviewed SHAs are unchanged). Full session notes, exact
commands and the checkpoint inventory:
[`01-financial-sentiment-distillation/notes/SESSION_2026-10-24_CPU_INFERENCE.md`](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/01-financial-sentiment-distillation/notes/SESSION_2026-10-24_CPU_INFERENCE.md).
No training, checkpoint download or student inference was run.

## Status

| Item | Status |
|---|---|
| Three-seed GPU KD vs ordinary fine-tuning (CE), Kaggle T4 | **Complete** ([results](FIN01_KD_VS_CE_RESULTS_2026-10-22.md)). External macro-F1: KD 0.6595, CE 0.6626; paired difference -0.0032, 95% seed interval [-0.0233, +0.0169]. **No KD advantage was demonstrated. This is not evidence of equivalence.** Re-verified from the committed text-free artifacts with `scripts/verify_ablation.py`, without loading models. |
| Teacher (`ProsusAI/finbert@4556d13`) fp32 on CPU vs committed T4 predictions | **Measured 2026-10-24.** 453/453 PhraseBank test and 2,388/2,388 external predictions agree; accuracy / macro-F1 identical (0.9757 / 0.9646 and 0.7253 / 0.6682). |
| Teacher PyTorch dynamic int8 (`nn.Linear`, qnnpack) | **Rejected** under the validation-only rule fixed in code before measurement (macro-F1 drop at most 0.01 and agreement with fp32 at least 0.98). Validation agreement was 0.9725. Test and external figures are descriptive only: test macro-F1 -0.019; 15.8% of external predictions change, with negative recall falling from 0.761 to 0.501. |
| Student (KD/CE) CPU accuracy and reference verification | **PENDING**: checkpoints are in the Kaggle kernel outputs but not downloaded (approval needed). |
| Student quantization | **PENDING**, same dependency. |
| CPU latency (teacher and students) | **PENDING**: needs the student checkpoints and a quiet machine (load average was 25-102 on 11 cores while this was prepared). |

**What prediction agreement shows.** Matching the committed per-example predictions verifies
behavioural reproduction on the evaluated examples. It is not proof of identical checkpoint
bytes: different weights can give the same argmax on every evaluated example. The six ablation
checkpoints from 2026-10-22 have no recorded weight hash. Only the full-run seed-42 KD
checkpoint (`fin01_full_2fbda19`) has a committed SHA-256.

## Evidence

| File | SHA-256 |
|---|---|
| `01-financial-sentiment-distillation/results/cpu_2026-10-24/teacher_accuracy.json` (new) | `f64b662f6607a94a3db41597e2d834732f080aecaea5a8eb47eae498d668a0cc` |
| `01-financial-sentiment-distillation/results/kd_vs_ce_2026-10-22/compact_predictions.json.gz` (reference, unchanged) | `ec747ba7c3fa7eba9b9c32a85e9a2213232770472f297da415dc01e339b84a9a` |
| `01-financial-sentiment-distillation/results/kd_vs_ce_2026-10-22/ablation_summary.json` (unchanged) | `81a313266593977512c4f74c02357e19b6c6e155ca26f597d8db40ca1f9a6131` |

Integrity checks at integration: the reference files above match `evidence_manifest.json`, and
`verify_ablation.py` reproduces every per-seed score and paired interval.

## Tooling added

- `scripts/cpu_benchmark.py`: matched teacher / KD / CE CPU benchmark (fp32 and dynamic int8)
  on the frozen split-seed-42 validation/test splits and the external tweets. It verifies each
  checkpoint against the committed reference before reporting results. Missing, empty or
  partial reference runs, and mismatched IDs, order or labels, stop the run before any model
  loads. Any prediction disagreement fails verification and skips latency. Truncated runs are
  labelled `smoke`.
- Project-local `pyproject.toml` / `uv.lock` (Python 3.12, torch 2.14.1, transformers 5.19.0).
- `gpu_jobs/kaggle_ablation.py` now also hashes `best_student/*.safetensors` (not
  `last_epoch.pt`) in its artifact manifest. This applies to **future** runs only; it cannot
  add hashes for the existing outputs retrospectively.

## Pending approvals

1. Download student weights from the Kaggle outputs (best-student files only, never
   `last_epoch.pt`): about 706 MB for the matched `seed42_kd` / `seed42_ce` pair, or about
   2.1 GB for all six.
2. Student CPU inference after the download and the resource checks in the session notes
   (estimated 2.5-3 GB RAM for teacher + pair; not measured).
3. Latency only when the shared machine is quiet (load average below about 2).

Optional and not applied: a model-level CI job using the project lockfile. Root CI has no
torch; the reference-verification logic tests run there, and the tiny-model tests skip.
