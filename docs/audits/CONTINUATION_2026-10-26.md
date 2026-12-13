# Portfolio continuation after the Claude handoff

## Scope and branch

Codex resumed local work on 2026-10-26. Published audit base:
`21fd153fa24a4f223d16d223cde8ca12e058fffa`, still the head of open Draft PR #1
when checked. Work continues on `review/continuation-2026-10-26`; the published
audit branch and remote have not been advanced. No merge, push or PR update was
performed. No large download, model inference, generation or training was started.

The integration checkout was clean. No running portfolio experiment process was
found. Existing Claude processes were left alone. Source review worktrees were
read only; the existing SUM-06 experiment worktree received the verified results
commit. Other repositories, Git refs and shared caches were not changed.

Resource observation at takeover: 40 GiB disk free, 45% memory free, CPU load
averages 3.00 / 5.94 / 16.31. These are transient observations, not permission
to start any pending experiment. Existing Project 09's environment is about
1.2 GiB; it was reused, with no installation or cleanup.

## Completed work

### SUM-06: recover and verify the completed experiment

The previously approved two-cached-T5 CPU run had completed, leaving scores and
text-free per-article metrics uncommitted. Both 500-row checkpoints and the raw
JSONL were present. Their generator log records exit 0 at 21:11 Europe/Rome.

Recovery checks verified:

- All 500 frozen IDs in order, both model predictions and generation metadata
  matching their per-model checkpoints.
- All article/reference pairs matching the SHA-256-pinned test parquet.
- Scorer, generator, baseline, lockfile and project hashes matching the protocol
  committed before generation.
- Recomputed reference ROUGE scores, all 1,000-resample intervals, paired
  differences and per-article metrics matching saved outputs exactly.
- Runtime manifest model revisions, 2 CPU threads and CPU device.

ROUGE-Lsum (0-100 scale): Lead-3 36.33, T5-base 38.45, CNN/DM T5 38.40.
Base minus Lead-3: +2.12 [1.13, 3.13]; CNN/DM minus Lead-3:
+2.07 [1.06, 3.09]. Base minus CNN/DM: +0.05 [-0.95, 1.06]. Both improve
over Lead-3 under this protocol; the two-model difference is inconclusive,
not evidence of equivalence. This is not a clean fine-tuning effect because
the checkpoint lineages differ. Contamination, factual accuracy and human
review remain unresolved. The model input cap truncated 83% of articles;
Lead-3 sees the full article. The first eight sample articles had been inspected
in a prior smoke run, so the entire sample was not blind.

The existing run log records 3,026.32 seconds elapsed and 2,194,178,048 bytes
maximum RSS. These were not remeasured. No text-bearing raw data or generated
summaries were added to Git. A stdlib-only verifier recomputes aggregation and
provenance from the text-free artifact; it does not itself extract ROUGE or
establish checkpoint byte identity.

See [measured report](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/06-llm-evaluation-langsmith/notes/SUM06_CPU_T5_RESULTS_2026-10-26.md)
and `06-llm-evaluation-langsmith/results/cnndm_test500_cpu_t5_verification_v1.json`.
The experiment's original code/protocol commits and recovery commit were picked
onto the continuation branch with source provenance.

### Project 08: reviewed implementation and data evidence

Integrated the four source commits through
`171b917` from `review/project-08`, oldest first with `-x`. Tracked project
blobs match the source exactly. Training now honours `max_train_steps` and the
flip setting. Inference pairs seeds and requires a fresh run directory. Embedding
checks pin an offline model and distinguish descriptive similarity from
development-only exploratory copy controls. Existing evidence was preserved.

No task was selected. Subject personalization and category/style adaptation are
different experiments; the owner must choose. Licensed candidate data is
available with per-subject terms, but historical similarity reports include
test products/subjects and retrospectively inferred model provenance. No
validated copy threshold or image-quality result exists. The latest full
training/inference smoke was not rerun. The prior tiny-model result is
historical implementation evidence, not scientific image-quality evidence.

### Project 09: API and evaluation safeguards

Integrated nine source commits through `01a9186`, with source provenance.
Tracked blobs and committed results match the reviewed source exactly.
The previously outstanding cleanup finding is resolved: cleanup selects exact
API filenames, checks regular files without following symlinks, and retrieval
also refuses symlinks. Input corruption/path checks happen before model loading;
scoring consumes the same verified bytes. Results publish exclusively.

The age check enforces expiry at retrieval admission, not a revocation of a
transfer already in progress. Periodic cleanup is best effort and can be
delayed by scheduling or filesystem failures. This is not production readiness;
authentication and stub wrappers remain limitations.

The saved box/full baseline statistics were independently recomputed from
per-row scores (means and 2,000-draw cluster intervals) exactly, without running
predictors. The source reports were not regenerated. Ground-truth-derived boxes
exclude target detection from the primary result. BiRefNet remains unscored
on these held-out masks. Old v1 results remain identified with their original
manifest; future evaluation uses v2 with exact exported-file hashes.

## Validation actually executed

All checks below are local and offline; no GitHub Actions run exists for this
continuation branch.

| Check | Result | Scope |
|---|---|---|
| SUM-06 project suite | 46 passed | Includes five new tests rejecting corrupted text-free evidence; no model loaded |
| SUM-06 raw-output re-score | exact equality | All saved means, intervals, pairs and per-article metrics; source data remains uncommitted |
| Project 09 existing project-local environment | 104 passed, 1 Starlette warning | Synthetic/mocked models, including the selective cleanup fix; no weights |
| Root CPU workflow command, with new protocol/input tests | 739 passed, 10 skipped, 4 notebook warnings | Root lockfile, no torch; Project 04 verified data available locally |
| Mocked segmentation API workflow command | 37 passed, 1 Starlette warning | No weights, network or GPU |
| CI lint gate E9,F63,F7,F82 | passed | Whole repository |
| Shell syntax / GPU manifest | passed | `bash -n`, JSON parsing, root manifest tests; no job launched |
| Project 08/09 source comparisons | exact tracked blobs | Intentional shared-doc/CI changes are outside those project trees |
| Saved segmentation statistics | exact key means/intervals | Box and full reports, all three baseline methods |

Ten root skips: eight FIN-01 torch cases plus Project 08 dataset-loader and
SDXL-smoke modules. On a CI checkout without Project 04 data, one additional
data-dependent skip is expected (738 passed, 11 skipped); that count has not
been observed remotely. Four root warnings are existing missing notebook cell
IDs; the API warning is the upstream test-client deprecation. No warnings were
suppressed or test gates weakened.

The two new pure-CPU Project 09 test files are now included in the workflow.
The SEG-09 launcher still exits blocked; its message now identifies the compute
approval rather than incorrectly saying labelled data is absent. GPU inventory
blockers and the audit/dataset/reproduction documents were updated accordingly.
No automatic training/download recipe was added.

## Remaining work and owner decisions

1. Review this local branch before a separately authorized push/PR update.
   Keep PR #1 Draft and do not merge into main.
2. Project 08: choose identity personalization or style adaptation, then approve
   platform, dataset and budget before GPU work. Copy controls remain unexecuted.
3. Project 09: approve CPU (~2.7 hours in the previous estimate) or MPS/GPU for
   BiRefNet, or leave pending. No segmentation model inference was resumed here.
4. FIN-01: student download (~706 MB minimum pair) and subsequent CPU work remain
   pending. Prediction agreement is not proof of byte-identical checkpoints.
5. Project 04 TinyLlama and Project 05 LiveQA reranking remain pending; deleted
   LiveQA training material was not retrieved.
6. Project 07 has no separate Claude review worktree in the supplied sessions.
   Its existing matched PEFT protocol remains CPU-tested but GPU-unexecuted;
   gated model access, a pinned revision and compute approval are outstanding.
7. FLAN-T5 downloads and hosted SUM-06 remain pending. Paid APIs remain excluded.
8. The malformed `main 2` ref in the original checkout was not repaired. This
   integration clone fetches normally. No caches, worktrees or branches were removed.
