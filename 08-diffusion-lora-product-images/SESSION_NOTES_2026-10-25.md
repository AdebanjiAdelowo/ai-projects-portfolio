# DIFF-08 session notes, 2026-10-24/25 (branch `review/project-08`)

Internal working notes for the integration session. Not public README content.

Base: `origin/audit/nine-projects-2026-10` at `d251f7e`. No GPU, MPS, paid API or
hosted job was used. No model was trained on real images.

Evidence status and integration details as of reviewed HEAD `b068935`:
`INTEGRATION_HANDOFF_2026-10-26.md`. Where this file and the handoff differ,
the handoff is current.

## 1. Re-check of the 2026-10-20 trainer fixes

All checks run on CPU in `.venv` (torch 2.14.1, diffusers 0.41.0, transformers
5.19.0, peft 0.21.2, accelerate 1.15.0; `uv.lock`). Tiny random SDXL tests
establish code behaviour only, not image quality.

| Area | Status | Evidence |
|---|---|---|
| Resize-then-crop order | holds | new `test_resize_then_crop_keeps_the_product`: 400x300 probe keeps >50% product pixels; SDXL `original_size`/`crop_top_left` = (300, 400)/(0, 10) |
| Cosine LR reaches 0 | holds *only when the epoch cap is not hit* | see defect D2 |
| Adapter export/loading | holds | `test_infer_loading_path_reproduces_trained_adapter` (diffusers file == PEFT adapter); new check that LoRA images differ from base under identical prompt and noise |
| Bit-exact resume | holds | smoke test now resumes mid-epoch at step 2 and crosses an epoch boundary to step 6 |

Baseline before changes: 13 passed (14 min 45 s; machine load average ~100).
After changes: 16 passed in 6 min 13 s (`tests/` with `TINY_SDXL_TOKENIZER_DIR`
set), plus 15 new data tests in 0.4 s. Total 31 tests.

**Smoke-test currency:** that 16-passed run used the working tree that became
`10a93eb` (D1 to D3 included). `b068935` later changed `infer.py`'s CLI
(`--output` to `--run_dir`) and the smoke test's infer call; the full smoke test
(tiny training and generation) has **not been rerun since**. The synthetic
`test_infer_outputs.py` covers the new CLI without generation.

### New defects found and fixed (commit `10a93eb`)

- **D1** `build_dataloaders` hard-coded `center_crop=True, random_flip=True`; the
  YAML `dataset.random_flip: false` (the documented way to stop mirroring logos
  and text, issue L5) had no effect. Now passed through from the config.
- **D2** The training loop stopped at `num_train_epochs` while the cosine schedule
  was sized for `max_train_steps`. Shipped config (100 images, batch 1,
  accumulation 4, 10 epochs, 2000 steps) stops at **step 250 of 2000 with LR at
  0.985 of peak** (measured with diffusers' `get_scheduler`). The 2026-10-20 smoke
  test did not catch it because its 4 steps fit in one epoch. Epochs are now
  derived from `max_train_steps` (as in diffusers' trainers); the regression
  test sets `num_train_epochs: 1` with 6 steps over a 4-step epoch.
- **D3** `infer.py` drew all images from one generator, so image k's noise
  depended on earlier prompts and batch size, and a missing `--prompts_file`
  silently fell back to built-in prompts. Now: seed `seed + k` per image shared by
  base and LoRA, `--base_prompts_file`, explicit `--weight_name`, `pairs.json`
  manifest (prompts, seeds, settings, LoRA SHA-256), and an error on a missing
  prompts file.

### Defects found, not fixed (documented for the owner)

- *[Guarded in round 2, section 9.]* `generate_captions.py` assigns train/val **per image at random**, ignoring
  product identity, and the README quick start uses it. Use
  `split_products.py --training-metadata` instead. Left unchanged pending the
  task decision (it may be replaced by metadata captions).
- *[Guarded in round 2, section 9.]* `curate_dataset.py` writes outputs by bare filename from a recursive glob, so
  same-named files in different folders overwrite each other silently; it keeps
  no provenance or licence. The new `build_*_manifest.py` + `validate_metadata.py`
  path replaces it for the candidate datasets.
- `sks` is a known rare-token choice with a prior meaning in CLIP (a rifle); keep
  it for comparability with DreamBooth but note it in results.

## 2. Task definition: needs owner approval

The README describes **style/domain adaptation** ("consistent, on-brand eyewear
imagery" from one trigger token), while `GPU_RUNBOOK.md` asks for
**product-identity fidelity on unseen test products**. These conflict: an adapter
trained on products A and B cannot be expected to reproduce product C's identity.
Measured evidence (section 4) supports splitting them into two well-defined tasks.
*[Superseded by `INTEGRATION_HANDOFF_2026-10-26.md` section 4, which presents
both options without selecting one. The decision is the owner's.]*

| | Option A: product identity | Option B: category/style adaptation |
|---|---|---|
| Question | Can a LoRA reproduce one specific object in new scenes? | Does a LoRA shift SDXL toward a catalogue style for unseen eyewear? |
| Data | DreamBooth dataset objects, one adapter per subject | ABO eyewear, product-disjoint split |
| Held-out unit | new prompts; subjects split into dev (tuning) and test (report) | unseen frame designs |
| Main metrics | subject similarity to references (embedding), prompt fidelity (CLIP-T), blind human identity rating, memorization vs training photos | prompt fidelity, blind style preference, diversity, memorization |
| Strength of evidence | identities clearly separable (sec. 4) | weak: different frames look alike; SDXL base already renders white-background eyewear well, so gains may be small |

An earlier draft of these notes recommended A with `pink_sunglasses`; no option
has been selected. Either is a change of task framing and README scope and is
not implemented without approval. Under A, `random_flip` should be `false` (identity) and
checkpoint selection must use dev subjects only.

## 3. Licensed data candidates (verified 2026-10-24)

Local copies live outside git and outside iCloud at `~/datasets/diff08`
(`$DIFF08_DATA_ROOT`, 419 MB including archives). Nothing was trained.

### DreamBooth dataset (`google/dreambooth`, archived 2024-05-09)

- Archive `dreambooth-main.tar.gz` SHA-256 `10fdb5c0…8658` (111,990,999 bytes).
- Licences per subject from `references_and_licenses.txt` (parsed by
  `build_dreambooth_manifest.py`): authors' photos are CC BY 4.0 (repository
  licence); Unsplash subjects are under the Unsplash License (training and
  modification permitted; no compiling a competing service). `red_cartoon` is
  commissioned art and is rejected.
- 20 object subjects (pets excluded), 107 images, 4 to 6 views each, all square.
  `validate_metadata.py`: 0 errors, 0 warnings at min side 512; no near-duplicates
  within or across subjects. 7 images are under 1024 px (backpack 00/01, clock 01,
  teapot 01/02/03, vase 04).
- Visual review: identities consistent within subjects.
  `pink_sunglasses/04` has black letterbox bars (crop or exclude); `backpack`,
  `clock` and `can` show people or hands; `can` and `backpack` carry third-party
  branding. Cleanest subjects (authors' photos, no people): `shiny_sneaker`,
  `fancy_boot`, `colorful_sneaker`, `candle`, `rc_car`, `robot_toy`.
- Contamination risk: the images have been public since 2022, so SDXL may have
  seen some of them. The base-vs-LoRA comparison shares that exposure.

### Amazon Berkeley Objects (ABO), eyewear subset

- CC BY 4.0, credit "Amazon.com". `abo-listings.tar` SHA-256 `b7f7ceac…44e3`;
  `images/metadata/images.csv.gz`; 313 originals fetched one by one (30 MB).
- 119 eyewear-type listings: 2 excluded (a shirt dress mislabelled SUNGLASSES; a
  TEST001 listing), safety glasses excluded by type.
- **Grouping**: colour variants and marketplace duplicates share a frame design,
  so `product_id` is a frame-family key (Obsidian `OB NN`, Générique model number,
  all Naivo as one group). The Obsidian glasses-case photo appears under several
  frames; merging on shared images chained 25 frame designs into one group, so
  images shared across frame designs are excluded instead. Result: 20 groups,
  313 images, 5 to 54 per group.
- dHash duplicate check: 0 exact duplicates across groups; 71 cross-group
  near-duplicate flags at the default thresholds (6 at dHash<=2/colour<=8, 1 at
  <=1/<=4). Visual review: **all reviewed flags are different frames in Amazon's
  standard front/top/side poses**, so run the splitter with
  `--near-duplicates warn`. OB01 and OB03 (both silver aviators) are near
  indistinguishable; both landed in train. Merge them if this data is used.
- Split (seed 42): train 14 groups/202 images, validation 2/24, test 4/87.
  `naivo-all` is 54 of the 87 test images: weight test metrics per product.
  OB10 (test) resembles OB12 (train).
- Captions are metadata templates ("a product photo of sks sunglasses, tortoise
  square frame, white background"); 47 distinct captions. Review before use.

Committed evidence: `results/data_validation_2026-10-25/` (paths shown as
`$DIFF08_DATA_ROOT`; no images or full manifests).

## 4. Embedding similarity (historical descriptive measurement, CPU, 2026-10-25)

*Historical: produced by the `calibrate` subcommand, since renamed `describe`.
Computed on all products, including ABO test products and every DreamBooth
subject; model revision not recorded at the time (inferred `75de2d55…`). See
`results/data_validation_2026-10-25/EVIDENCE_STATUS.md`.*

`scripts/embedding_check.py calibrate` (historical name), `google/siglip2-base-patch16-224`
(Apache-2.0, already in the shared HF cache, loaded offline). Cosine similarity of
L2-normalised image features:

| | DreamBooth objects (20 subjects, 107) | ABO eyewear (20 frames, 313) |
|---|---|---|
| same product: median / max | 0.897 / 0.979 | 0.863 / 0.986 |
| different products: median / p95 / max | 0.525 / 0.650 / 0.845 | 0.747 / 0.881 / **0.981** |

DreamBooth identities separate cleanly; on ABO, different frames are often more
similar than two views of one frame, so ABO cannot support an identity claim.
These are descriptive statistics of one embedding model on small sets, not a
validated identity metric; human review remains required.

*[Superseded, section 9: these maxima are descriptive, not validated thresholds, and
were computed with held-out products included.]* Memorization thresholds (`threshold_identity_task` = max same-product
similarity, `threshold_category_task` = max different-product similarity):
DreamBooth 0.979 / 0.845; ABO 0.986 / 0.981. The dHash screen
(`memorization_check.py`) stays as a cheap exact-copy check, but its false
positives on ABO make it unsuitable as the only memorization test there.

## 5. Evaluation protocol prepared (not run)

1. Prompts: `scripts/make_eval_prompts.py identity --class-noun glasses` gives 25
   matched pairs from DreamBooth's object prompts
   (`configs/eval/dreambooth_object_prompts.txt`, CC BY 4.0): LoRA "a sks glasses
   in the snow", base "a glasses in the snow". `category` mode builds one pair per
   distinct held-out test caption (16 for the ABO test split).
2. Seeds: `infer.py --seed 0 --num_images 4` gives seeds 0..3 per prompt, shared
   by base and LoRA; recorded in `pairs.json`.
3. Fixed settings: Euler scheduler default from the pipeline, 30 steps, guidance
   7.5, same negative prompt, 1024 px; record dtype/device/LoRA SHA-256.
4. Selection: number of steps and rank chosen on dev subjects (or ABO validation
   products) only; test subjects/products scored once.
5. *[Revised, section 9: threshold from `controls` on development products only, exploratory.]*
   Memorization: `embedding_check.py screen --threshold <task threshold>` plus
   `memorization_check.py` against the training images; flagged images go to
   human review.
6. FID/KID: **not reported**. With 4 to 6 reference images per subject (or 87
   test images) FID is dominated by estimator bias and has no meaningful
   uncertainty; use paired per-prompt metrics with bootstrap intervals over
   prompts and subjects instead.

## 6. Pending, with exact commands (all need approval)

- Task decision (section 2).
- Hosted GPU smoke run, then training. No GPU job was created. Under option A,
  per subject:
  ```bash
  python scripts/build_dreambooth_manifest.py --dataset-dir $DIFF08_DATA_ROOT/dreambooth/src/dreambooth-main/dataset \
      --subjects <subject> --output data/manifests/<YYYY-MM-DD>_<subject>.csv
  python scripts/validate_metadata.py --metadata data/pink_sunglasses.csv --trigger sks --min-side 1024 --min-views 4
  # trainer metadata: all views split=train; a dev subject supplies split=val
  accelerate launch scripts/train.py --config <reviewed yaml, random_flip: false, mixed_precision fp16 on T4>
  python scripts/make_eval_prompts.py identity --class-noun glasses --output-dir results/eval_prompts/pink_sunglasses
  python scripts/infer.py --base_model stabilityai/stable-diffusion-xl-base-1.0 --lora_weights outputs/lora_weights \
      --prompts_file results/eval_prompts/pink_sunglasses/lora_prompts.txt \
      --base_prompts_file results/eval_prompts/pink_sunglasses/base_prompts.txt --seed 0 --num_images 4 \
      --run_dir results/runs/<YYYY-MM-DD>_<subject>_<config-hash>   # new directory per run
  ```
  The trainer's validation loss currently reads a `val` split from the same
  metadata file; option A needs a dev-subject val set, a small change to plan
  after approval.
- SDXL base weights (~7 GB fp16 for the pipeline) are not in the local cache;
  only needed on the GPU host.

## 7. Shared-infrastructure changes proposed (not applied)

1. **CI**: `tests/test_data_manifests.py` uses only numpy/Pillow/pytest (already
   in `.github/workflows/audit-cpu-requirements.lock.txt`) and runs under the
   existing `08-diffusion-lora-product-images/tests` path; no workflow edit is
   needed. `test_dataset_loader.py` skips without torch, like the smoke test.
2. **`gpu_jobs/fetch_data.sh`**: add a `DIFF-08` case:
   ```bash
   DIFF-08)
     mkdir -p "$ROOT/dreambooth" "$ROOT/abo"
     curl -4 -fL -o "$ROOT/dreambooth/dreambooth-main.tar.gz" https://codeload.github.com/google/dreambooth/tar.gz/refs/heads/main
     echo "10fdb5c01600bb54ed295754318f46fc8d7709cb5a015141b1f4f277d38d8658  $ROOT/dreambooth/dreambooth-main.tar.gz" | sha256sum -c
     tar -xzf "$ROOT/dreambooth/dreambooth-main.tar.gz" -C "$ROOT/dreambooth"
     ;;
   ```
   (The archive is from an archived repository, so the hash should stay stable;
   re-verify on first use. ABO images are fetched by `build_abo_manifest.py --download`.)
3. **`docs/audits/GPU_JOBS_FOR_CLAUDE_CODE.md` / `gpu_jobs.json` DIFF-08 entry**:
   blocker text should change from "real licensed product images absent" to
   "licensed candidates validated (DreamBooth objects, ABO eyewear); task
   definition awaiting owner approval; GPU not approved".
4. **`ISSUES_2026-10-20.md`**: add D1 to D3 above (D2 is high severity: it would
   have silently trained for 12.5% of the planned steps), and note L5 is now
   actionable because `random_flip` is honoured.
5. **Original checkout**: `refs/heads/main 2` is a broken ref (likely an iCloud
   duplicate) that makes `git fetch` fail in every worktree. Not touched; the
   owner should inspect and remove it.

## 8. Environment notes

- Worktree `.venv`: 761 MB, mostly hard links into the shared uv cache.
- `~/Documents` is iCloud-synced; `fileproviderd` used ~60% CPU while the venv was
  created. Data was put in `~/datasets/diff08` to avoid sync stalls.
- Tokenizer for the tiny-SDXL smoke test: CLIP BPE files read from the cached
  `dreamlike-art/dreamlike-diffusion-1.0` snapshot (read only):
  `TINY_SDXL_TOKENIZER_DIR=$(ls -d ~/.cache/huggingface/hub/models--dreamlike-art--dreamlike-diffusion-1.0/snapshots/*/tokenizer)`.

## 9. Round 2 (2026-10-25): review findings addressed

No training, image generation, embedding inference on images, downloads, pushes
or shared-file changes. The cached SigLIP2 model was loaded once offline, without
embedding any image, to check that revision pinning and provenance work with the
real stack.

1. **Thresholds are exploratory.** The committed calibration JSONs are unchanged
   and labelled in `results/data_validation_2026-10-25/EVIDENCE_STATUS.md`:
   descriptive maxima only, computed with ABO test products and all DreamBooth
   subjects included, model revision inferred (`75de2d55…`, the only cached
   snapshot). `embedding_check.py` now has:
   - `describe`: descriptive statistics, refuses products listed in
     `--holdout-csv` unless `--include-holdout-products`, and labels that case;
     no field is called a threshold.
   - `controls`: development-only (requires `--holdout-csv`, refuses overlap
     before loading the model). It reports detection of the known copy and six
     deterministic transforms (JPEG q60, 50% resize, 90% centre crop, flip, 5°
     rotation, 115% brightness), a copy counting only when its nearest reference
     is its own source. False-flag rates come from leave-one-out nearest distinct
     images, split into same and different product. The output is a threshold
     grid and the lowest threshold with no false flags of each kind. It is
     labelled exploratory. **PENDING** command in `EVIDENCE_STATUS.md`.
   - `screen`: every report states that flags are leads for human review and
     that unflagged images are not shown to be free of memorization.
   - Reports are written with exclusive create and never overwritten.
2. **Pinned embedding model.** `--revision` (default
   `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`), offline by default
   (`local_files_only=True`; `--allow-download` to opt in), both passed to the
   processor and the model. Each report records model and processor class,
   requested and resolved commit, processor-config hash, the SHA-256 of
   `config.json`, `preprocessor_config.json` and `model.safetensors`, and the
   transformers/torch versions. transformers 5.19 leaves `config._commit_hash`
   unset (observed: `null`), so the commit is resolved from the cache snapshot
   path, and a mismatch with a full-SHA `--revision` is an error. Real offline
   load: resolved `75de2d55…`, model.safetensors `61292338…a0b`.
3. **Protected inference artifacts.** `infer.py --output` is replaced by a
   required `--run_dir` that must not exist (even empty). Inputs and the adapter
   are checked, the adapter hashed, and the directory claimed **before** any
   model loads. All files are written in exclusive-create mode. torch/diffusers
   are imported lazily, so the guard tests run in CI.
4. **Quick-start hazards.** The README quick start now leads with the
   product-disjoint path and names both hazards.
   - `generate_captions.py` requires `--split none|image`, and `image` warns
     before any model loads.
   - `curate_dataset.py` refuses duplicate input filenames and existing outputs
     before writing; its unused imports (`os`, `shutil`, `hashlib`) were removed.
   - The README's old `infer.py --prompt` example never matched the CLI; it is
     replaced.

New tests (all synthetic, CPU, no torch needed except where noted):
`test_infer_outputs.py` (6), `test_embedding_check.py` (13, mocked
transformers/torch/huggingface_hub), `test_quickstart_guards.py` (5); the
`describe` unit test replaces the old threshold test in `test_data_manifests.py`.

Integration note: `docs/audits/CPU_REPRODUCTION.md` and the GPU job inventory do
not reference `infer.py --output` for DIFF-08, so no shared doc needs updating
for the CLI change.

## 2026-10-27 owner task decision

The owner selected subject identity personalization, one adapter per object.
See [the identity protocol](IDENTITY_PROTOCOL_2026-10-27.md). Subject roles are
frozen (10 development, 10 final; pink_sunglasses reserved final); 107 cached
image hashes verified. A development request for robot_toy was prepared without
loading any model. Final adaptation requires a development-frozen protocol.
Task selection does not approve training, generation, embedding controls,
downloads or GPU execution. Historical task-pending statements above are superseded
by this dated decision; historical evidence remains unchanged.

## 2026-11-28 GPU smoke closeout

The owner-approved November 8 device-fix run completed on a Kaggle Tesla T4.
Four initial updates, two resumed updates and four paired smoke images were
verified. Independent CPU inspection on November 28 confirmed optimizer counters,
bitwise-equal resumed optimizer and adapter files, finite adapter tensors,
inference adapter hashes, image dimensions and matched seeds. This measures
pipeline execution. Quality and memorization evaluation remain pending.
[Measured smoke report](KAGGLE_GPU_PREFLIGHT_2026-11-08.md#successful-device-fix-run)
