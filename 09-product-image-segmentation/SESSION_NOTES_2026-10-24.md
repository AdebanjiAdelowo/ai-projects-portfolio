# Project 09 session notes, 2026-10-24/25

Branch `review/project-09`, worktree `ai-portfolio-sessions/project-09`, based on
`origin/audit/nine-projects-2026-10` @ `d251f7e`. Nothing pushed.

## Status

| Item | Status |
|---|---|
| API correctness (load locks, admission, decode, outputs) | FIXED, regression-tested (mocked models) |
| BiRefNet wrapper | FIXED: revision pinned, upstream preprocessing; real CPU smoke run passed |
| U2Net, MODNet, SAM 2 wrappers | STUBS, unchanged. `load()` raises `NotImplementedError`; the API returns 501 for `u2net`; MODNet and SAM 2 are not wired in |
| Licensed held-out set | SELECTED and audited: Finegrain Product Masks Lite (MIT), see EVALUATION_PROTOCOL.md |
| Label-free baselines | MEASURED (below) |
| BiRefNet held-out evaluation | **PENDING approval** (compute, see below) |

Mocked API tests check request handling only. They say nothing about
segmentation accuracy or production readiness (there is still no auth, rate
limiting per client, or monitoring).

## Changes

1. uv project environment (`pyproject.toml`, `uv.lock`): core/API deps,
   `model` extra (adds `timm`, `einops`, `kornia`, which BiRefNet's remote code
   imports and `requirements.txt` lacked), `data` extra, `dev` group.
2. API (`api/main.py`):
   - one load lock per model; before, BiRefNet's first load (minutes when
     downloading) blocked requests for every model;
   - uploads decoded in a worker thread, with only the JPEG/PNG/WebP decoders
     (the client's `Content-Type` chose nothing; Pillow would decode e.g. a GIF
     sent as `image/png`), and EXIF orientation applied;
   - at most `SEGMENTATION_MAX_PENDING` (default 4 x concurrency) requests
     admitted; extras get 503 with `Retry-After`, so queued decoded images
     (up to 40 MP each) cannot accumulate without bound;
   - outputs moved to `outputs/api/` and `upload_*` files older than
     `SEGMENTATION_OUTPUT_TTL_SECONDS` (default 3600, 0 disables) are pruned.
     The `/outputs` mount previously served the whole `outputs/` tree,
     including CLI masks with guessable names and eval results.
3. `refine_mask` ignored its `threshold` (always 0.5), so the API's
   per-request threshold did nothing with the default `refine=true`.
4. BiRefNet: pinned to `e2bf8e4` (current main, 2026-02-04; weights SHA-256
   checked against the cached blob). Loading `trust_remote_code` unpinned runs
   whatever code is on main. Preprocessing now follows the model card
   (stretch resize to 1024, PIL bilinear, ImageNet normalisation) instead of a
   letterbox with black padding.
5. `evaluate.py`: `--refine` was `store_true` with `default=True`, so it could
   never be disabled; mask/image shape now checked.
6. `.gitignore`: `data/` also matched `src/data/`.
7. New held-out pipeline: `scripts/prepare_finegrain.py`,
   `src/evaluation/protocol.py`, `scripts/evaluate_heldout.py`, GrabCut baseline.

## Tests

`uv run pytest`: 69 passed (CPU, no network, no weights). Of these, 7 API tests
and 1 refine test are new and were confirmed to fail on the previous code;
3 BiRefNet wrapper tests use a stand-in network and skip without torch; 7
protocol tests.

## Measured results (new evidence, 2026-10-25, CPU)

Frozen protocol v1 (EVALUATION_PROTOCOL.md). Mean with 95% cluster-bootstrap
interval (102 clusters). Files: `results/finegrain_box_baselines_v1.json`,
`results/finegrain_full_baselines_v1.json`, commit `cb4c988`.

Primary, box-conditioned (120 target masks):

| Method | IoU | Dice | Boundary F1 | Precision | Recall | MAE | median ms |
|---|---|---|---|---|---|---|---|
| box_fill | 0.478 [0.449, 0.509] | 0.624 [0.595, 0.653] | 0.035 [0.019, 0.052] | 0.478 | 1.000 | 0.152 | 6 |
| center_rectangle | 0.547 [0.519, 0.574] | 0.687 [0.659, 0.714] | 0.200 [0.176, 0.227] | 0.706 | 0.724 | 0.084 | 6 |
| grabcut | 0.784 [0.744, 0.823] | 0.856 [0.820, 0.889] | 0.727 [0.687, 0.766] | 0.847 | 0.897 | 0.035 | 604 |

Paired, GrabCut minus box_fill: IoU +0.306 [+0.271, +0.340], boundary F1
+0.692 [+0.651, +0.735].

Diagnostic, whole image vs union of masks (103 images): whole-image foreground
IoU 0.167 [0.139, 0.197]; centre rectangle IoU 0.272 [0.232, 0.311].

These are reference floors, not model results. The box gives every method a
strong prior, so GrabCut is a demanding baseline here.

## Pending: BiRefNet held-out run (needs approval)

CPU smoke (2 rows, not reported as a result): 41-44 s per box crop on 4
threads, peak RSS 2.7 GB, load 8-13 s from the cached weights (no download).
Estimated CPU cost: box protocol 120 x ~42 s, about 85 min; full protocol
103 x ~45 s, about 75 min. MPS would be much faster but is GPU use on a
shared machine.

Exact commands (offline, cached weights):

```bash
cd 09-product-image-segmentation
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_heldout.py --protocol box \
  --methods grabcut birefnet --threads 4 \
  --output results/finegrain_box_birefnet_v1.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_heldout.py --protocol full \
  --methods center_rectangle birefnet --threads 4 \
  --output results/finegrain_full_birefnet_v1.json
```

With `--methods grabcut birefnet` the output includes the paired
`birefnet - grabcut` differences. For MPS add `--device mps` (requires
approval). The publisher's own box-guided BiRefNet figure (Dice 91.5%, MAE
0.0194; version and box protocol unstated) is a loose external reference, not
a target.

## Limitations

- 120 masks, 102 clusters, no category labels: intervals are wide, and
  per-category (user photo vs packshot) analysis is impossible.
- The box comes from the ground truth. Results measure segmentation given a
  correct box, not end-to-end product detection.
- Photo-level provenance of the 50 user-generated images is not documented by
  the publisher; MIT applies to the release as stated on the card.
- Possible image-level overlap with BiRefNet's web-scale training data cannot
  be excluded; the listed training sets do not include this dataset.
- Masks are binary, so no alpha-matting evaluation is possible.
- Latency is wall-clock on a shared, loaded laptop CPU (other sessions active);
  treat it as indicative only.
- `refine_mask` fills interior holes, which is wrong for objects with
  openings (mug handles, glasses frames); evaluation uses raw output.
- `metrics.connectivity_error` is a component-count difference, not the
  Composition-1K connectivity metric, and `gradient_error` is unnormalised
  (sum / 1000), so both depend on resolution. They are not used in the
  held-out protocol.

## Follow-up, 2026-10-25: review items

1. **Inputs verified.** Manifest v2 (`src/evaluation/inputs.py`,
   `prepare_finegrain.py`) records the SHA-256 of every exported file; v1
   recorded only the source mask bytes, while the exporter writes re-encoded
   binary PNGs. `evaluate_heldout.py` checks the pinned dataset, revision and
   parquet hash, then every scored image and mask (regular file, allowed
   relative path, hash, size) before any model is constructed, and scores the
   verified bytes. A v1 manifest is refused.
2. **Outputs protected.** `--output` must not exist (dangling symlinks
   included) and must not resolve into the data directory, checked before any
   data or model is loaded. Results are published by hard-linking a temporary
   file, which fails if the path appeared mid-run (the temporary result is
   kept). `prepare_finegrain.py` refuses a non-empty `--out`.
3. **Expiry enforced.** `/outputs/{kind}/{name}` replaces the `StaticFiles`
   mount: it serves only API-named PNGs, checks the age on the opened file and
   returns 404 (deleting it) past the TTL, with `Cache-Control: no-store`.
   Pruning runs at startup, every `SEGMENTATION_PRUNE_INTERVAL_SECONDS`
   (default 300) in a lifespan task, and before each segmentation. On-disk
   lifetime while running is at most TTL + interval; serving never exceeds the
   TTL. A stopped server keeps files until its next start.

Tests: 99 passed (`uv run pytest`). New: 20 synthetic input/output tests
(corrupted, replaced, missing and symlinked files; manifest tampering, path
traversal; existing, aliased, symlinked and racing outputs, each asserting no
model was constructed and inputs are byte-identical), 10 mocked-clock expiry
tests. Against the previous API code, the CLI-named-file test fails
(StaticFiles served it); the clock-based tests cannot run there because that
code had no injectable clock.

**Evidence preserved.** The committed baseline results are unchanged and cite
the v1 manifest `7daa1d492108f1ce934c11817f4a122517269a903de0b7ddce91d7d47f169dda`
(`data/finegrain_lite/`, kept). The v2 export was regenerated offline from the
cached parquet into `data/finegrain_lite_v2/` (manifest
`c0d27fa5d0dded7b83ac2fb6cddac91c9a78811c7588f6bfd6ee10f29f4a5c83`): all 240
image and mask files are byte-identical to the v1 export and every v1 record
field is unchanged (v1 `mask_sha256` = v2 `source_mask_sha256`), so the
baselines were scored on the same bytes v2 now pins. New runs cite the v2
manifest. No inference, downloads, pushes or dependency changes were made.

The pending BiRefNet commands above now default to `data/finegrain_lite_v2`.

## Follow-up, 2026-10-26: prune selectivity

- `prune_outputs` now applies the retrieval rule: only entries whose name
  fully matches `OUTPUT_NAME` (`upload_<32 lowercase hex>_<tag>[_mask].png`)
  and that are regular files (checked with `lstat`, never following
  symlinks). Previously it globbed `upload_*.png`, so malformed names and
  symlinks were deleted, and a directory with such a name raised
  `PermissionError`, which would abort startup and the periodic task.
- Retrieval opens with `O_NOFOLLOW` and requires a regular file; before, a
  symlink with an API name was served (its target's content).
- Tests (mocked clock): for each of startup, periodic and request-triggered
  cleanup, expired valid outputs are deleted while a fresh output, five
  malformed names, two CLI files, a symlink to an expired file outside the
  directory (target untouched), a dangling symlink and a directory survive;
  plus a count test and a no-serving test for symlinks/directories. All five
  fail on the previous code. Two earlier tests used names the API never
  writes (`upload_aa_x_mask.png`) and were updated to real API names.
- 104 passed. Results and exports untouched; no inference, downloads,
  pushes or shared changes.

## Proposed shared-infrastructure patches (for the integration session)

Not applied: they touch root files outside this project.

1. `.github/workflows/audit-cpu.yml`, after line 44, run the new protocol tests
   (dependencies already in the audit lock):

   ```diff
              09-product-image-segmentation/tests/test_metrics.py \
   -          09-product-image-segmentation/tests/test_pipeline.py
   +          09-product-image-segmentation/tests/test_pipeline.py \
   +          09-product-image-segmentation/tests/test_protocol.py \
   +          09-product-image-segmentation/tests/test_heldout_inputs.py
   ```

   `tests/test_birefnet_wrapper.py` skips without torch, so it can be added
   too but will not run in that environment.
2. `docs/audits/CPU_REPRODUCTION.md` line 15: same addition.
3. `docs/audits/DATASETS_AND_LEAKAGE.md` line 20, replace the 09 row with:
   `| 09 | finegrain/finegrain-product-masks-lite, 120 masks / 103 images | revision 17c618f, parquet SHA-256 09523852… | MIT (card) | no | one target object per mask; GT-box protocol; near-duplicate clusters; not in BiRefNet's listed training sets |`
4. `docs/audits/FINAL_AUDIT_2026-10-20.md` line 61: baselines measured; BiRefNet
   pending compute approval (not "no licensed labelled set").
5. `docs/audits/ISSUES_2026-10-20.md`: L1 (outputs never cleaned) fixed by TTL
   pruning; L2 (stubs) still open.
