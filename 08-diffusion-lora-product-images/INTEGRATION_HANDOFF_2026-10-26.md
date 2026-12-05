# DIFF-08 integration handoff (2026-10-26)

For the integration session. This handoff does **not** authorize integration into
`audit/nine-projects-2026-10`, which currently excludes Projects 07 to 09, or any
experiment. Not production-ready.

## 1. Branch state

- Branch `review/project-08`, worktree `~/Documents/GitHub/ai-portfolio-sessions/project-08`.
- Base: `d251f7e` (`origin/audit/nine-projects-2026-10`; local copy matched the remote tip on 2026-10-24).
- Independently reviewed HEAD: `b068935a3c619e064ece928193d523658ad4b94a` (working tree clean on 2026-10-26).
- The commit adding this file is documentation-only (this handoff, the session notes, `GPU_RUNBOOK.md`, `README.md`).

Commits since `d251f7e`, oldest first (this is the cherry-pick order):

| # | SHA | Content |
|---|---|---|
| 1 | `10a93eb6888e84eb80e0a30c804e38732d0ae036` | Trainer fixes D1 to D3, paired inference seeds, uv environment |
| 2 | `70103e79801203a85511c3194716b8800ddd5caf` | Data manifests, metadata validation, matched prompts, embedding screen, evidence |
| 3 | `b068935a3c619e064ece928193d523658ad4b94a` | Exploratory near-copy screen, pinned embedding model, protected inference runs, quick-start guards |
| 4 | documentation commit adding this file | Handoff and documentation corrections |

All changes are under `08-diffusion-lora-product-images/`. No shared file, workflow, `gpu_jobs/` file, root requirement or other project was changed.

Changed files, relative to the project directory (A = added, M = modified):

```
M  GPU_RUNBOOK.md                      M  scripts/curate_dataset.py
M  README.md                           M  scripts/dataset_loader.py
A  INTEGRATION_HANDOFF_2026-10-26.md   A  scripts/embedding_check.py
A  SESSION_NOTES_2026-10-25.md         M  scripts/generate_captions.py
A  configs/eval/dreambooth_object_prompts.txt
M  configs/lora_config.yaml            M  scripts/infer.py
A  pyproject.toml                      A  scripts/make_eval_prompts.py
A  uv.lock                             M  scripts/train.py
A  results/data_validation_2026-10-25/ (8 files, section 3)
A  scripts/build_abo_manifest.py       A  scripts/validate_metadata.py
A  scripts/build_dreambooth_manifest.py
A  tests/test_data_manifests.py        A  tests/test_infer_outputs.py
A  tests/test_dataset_loader.py        A  tests/test_quickstart_guards.py
A  tests/test_embedding_check.py       M  tests/test_train_smoke.py
```

## 2. What is demonstrated, and what is not

| Claim | Status | Basis |
|---|---|---|
| Trainer fixes: resize-then-crop, config augmentation flags (D1), training reaches `max_train_steps` with cosine LR at 0 (D2), bit-exact mid-epoch resume, adapter export equals loaded adapter | Demonstrated on a **tiny random SDXL on CPU** | `test_train_smoke.py` (16 passed, 6 min 13 s, working tree of commit 1), `test_dataset_loader.py` |
| Paired inference: seed `seed + k` shared by base and LoRA, `pairs.json`, LoRA output differs from base | Demonstrated on the tiny model (commit 1); CLI later changed | Same smoke run |
| `infer.py --run_dir` evidence protection | Demonstrated, synthetic, no generation | `test_infer_outputs.py` (commit 3) |
| Full smoke test on the current code | **Not rerun after `b068935`**, which changed the infer CLI and the smoke test's infer call | Needs approval (it trains and generates on CPU) |
| Licensed-data validation (DreamBooth objects, ABO eyewear) | Measured on CPU, 2026-10-24/25 | Section 3 |
| Embedding similarity reports | **Historical, descriptive only**. They include test products/subjects; model revision **inferred**, not recorded at the time | `EVIDENCE_STATUS.md` |
| Copy-detection controls (`embedding_check.py controls`) | Implemented and unit-tested with synthetic data; **never executed on real images** | Section 6 |
| Validated threshold, image quality, identity fidelity, memorization absence | **No claim** | Nothing measured |
| Task selection, GPU execution | **Pending owner approval** | Section 4 |

Tiny random-model tests establish code paths, not image quality.

## 3. Evidence files (SHA-256 at `b068935`)

All in `results/data_validation_2026-10-25/`; local paths are written as `$DIFF08_DATA_ROOT`. The JSON files are unchanged since `70103e7`.

```
b64d9100361ab284e90deab77f881f21687e051ae3acadb4cf48120d9184b136  abo_eyewear.embedding_calibration.json   (historical, descriptive)
56f7163076ca8a4873ab4fad000b834dcf372cdee8079a9d45470c11da5210e1  abo_eyewear.summary.json
bcaa1edc39726a34c245be4b55baac95c8074495126497008fd298bfc73ca939  abo_eyewear.validation.json
6dbcd95795754542bfeec73801e30fd25b104617f875d62d348edc1aa4d65d21  abo_eyewear_split_assignment.json
83e1b216c4ef0edac0fabbbfcff4759dec130cdfba8ee1ca22052f93fc64260a  abo_eyewear_split_manifest.json
cb8ea6289319974a3974ecbe2c80fbd7ce4336d525765a15defc72dd2682a079  dreambooth_objects.embedding_calibration.json   (historical, descriptive)
c2ac76b8b598dd2d3f209444973523680e97f23a6df7a6ba60fd136ded7e797e  dreambooth_objects.validation.json
3f2db5264bf19883a3a220352223a60242af63ba07f70489b3c39eb340a5ebdd  EVIDENCE_STATUS.md
```

Other pinned inputs in the repository:

```
e9cd1d6887a47994bd1c567fe8651a236753672c34e68e010994766a1a38e673  configs/eval/dreambooth_object_prompts.txt
22abf7f85d2327eb82d374471a3315f3a36bf5b60b810262c3138d2e2e6de2af  uv.lock
62b4dc859de715b6529d7f287bd11c3674c19f3c941fa1703ea891e28c000b3c  pyproject.toml
```

## 4. Task decision (owner; not selected here)

The README describes style adaptation; the runbook asked for identity fidelity on unseen products. Those cannot both hold for one adapter.

**A. Subject personalization.** One adapter per object, trained on that object's own 4 to 6 photos (DreamBooth dataset).
- The subject set is split once into **protocol-development subjects** and **final subjects**. Steps, rank, learning rate, thresholds and prompt choices are tuned on development subjects only. Final subjects never influence those choices, but each still supplies its own adaptation images to train its own adapter.
- *Can measure:* subject resemblance in new scenes against the subject's reference photos (embedding similarity and blind human identity rating); prompt adherence (CLIP-T) against the base model given the class-only prompt; near-copies of the subject's training photos.
- *Unresolved:*
  - No development/final subject split exists yet.
  - The trainer's validation loss reads a `val` split from the same metadata file, so a development-subject validation set needs a small code change.
  - Resemblance metrics are not validated against human judgement.
  - Copy thresholds need executed controls.
  - Only one eyewear subject exists (`pink_sunglasses`, Unsplash, with letterbox bars in `04.jpg`).
  - The images have been public since 2022, so base-model exposure is unknown.

**B. Category/style adaptation.** One adapter trained on ABO eyewear training frames; evaluated on the 4 held-out frame designs.
- *Can measure:* whether prompts for unseen frames yield catalogue-style eyewear more consistently than base SDXL (blind preference, prompt adherence, diversity), and near-copies of training images.
- *Cannot claim:* reproduction of an unseen product's identity.
- *Unresolved:*
  - Different frames are often more similar to each other than two views of one frame (historical descriptive max 0.981), so style gains and leakage are hard to separate.
  - `naivo-all` is 54 of 87 test images.
  - OB10 (test) resembles OB12 (train).
  - OB01 and OB03 are near-identical (both in train).
  - Captions are metadata templates.
  - The base model may already do this well, so the effect may be small.

## 5. Offline checks

Commands (project lockfile, no network, no GPU; the smoke test skips without `TINY_SDXL_TOKENIZER_DIR`):

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-08/08-diffusion-lora-product-images
UV_OFFLINE=1 uv sync --frozen
env -u TINY_SDXL_TOKENIZER_DIR UV_OFFLINE=1 HF_HUB_OFFLINE=1 uv run --frozen pytest -q tests
```

Results (none rerun for this handoff):

| When | Check | Result |
|---|---|---|
| 2026-10-24, before commit 1 | baseline, original code, with smoke test | 13 passed (14 min 45 s) |
| 2026-10-24, tree of commit 1 | full suite with smoke test | 16 passed (6 min 13 s) |
| 2026-10-25, commit 2 | data tests | 15 passed |
| 2026-10-25, commit 3 | full suite, smoke skipped | 52 passed, 1 skipped (5.1 s) |
| 2026-10-25, commit 3 | torch-free environment (cached numpy 2.5.4, Pillow 13.0.0, pytest 9.1.1; CI pins 2.4.6/12.3.0/9.1.1 were not cached) | 49 passed, 2 skipped |
| 2026-10-25, commit 3 | `ruff check --select E9,F63,F7,F82 scripts tests` and `F401,F841` on changed files (ruff is not in the project lockfile; an existing binary was used) | clean |
| Independent review of `b068935` | offline suite | 52 passed, smoke excluded |

## 6. Pending commands (each needs approval; none was run)

Paths are templates; use a **new** dated directory per run. Reports and run directories are never overwritten. Embedding loading is pinned to `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` and offline by default (`--allow-download` to opt in).

**P1. Copy-detection controls, development products only (CPU, embedding inference).**
```bash
HF_HUB_OFFLINE=1 uv run --frozen python scripts/embedding_check.py controls \
  --metadata $DIFF08_DATA_ROOT/splits/abo_eyewear/train.csv \
  --holdout-csv $DIFF08_DATA_ROOT/splits/abo_eyewear/test.csv \
  --output results/data_validation_<YYYY-MM-DD>/abo_dev_controls.json
```
For option A, run it on development subjects once the subject split exists.

**P2. Tiny-SDXL CPU smoke rerun (trains and generates a random model).**
```bash
TINY_SDXL_TOKENIZER_DIR=$(ls -d ~/.cache/huggingface/hub/models--dreamlike-art--dreamlike-diffusion-1.0/snapshots/*/tokenizer) \
ACCELERATE_USE_CPU=true HF_HUB_OFFLINE=1 uv run --frozen pytest -q tests/test_train_smoke.py
```

**P3. Hosted GPU smoke.** On the approved host, rebuild the manifests there, because the local CSVs hold local absolute paths:
- run `build_*_manifest.py`, `validate_metadata.py` and `split_products.py --check-image-content` (with `--near-duplicates warn` for ABO);
- check the manifest SHA-256 against `abo_eyewear_split_assignment.json`;
- then run a reviewed config with `max_train_steps` of about 20 and `mixed_precision: fp16` on a T4. Record peak VRAM, throughput and checkpoint/resume behaviour.

**P4. Training (one adapter per subject for A, or one for B).**
```bash
accelerate launch scripts/train.py --config configs/<YYYY-MM-DD>_<task>_<subject-or-abo>.yaml
```
The config must set `training.output_dir` to a new directory. Under A, set `random_flip: false`.

**P5. Paired inference.**
```bash
python scripts/make_eval_prompts.py identity --class-noun <class> \
  --output-dir results/eval_prompts/<YYYY-MM-DD>_<subject>      # A
python scripts/make_eval_prompts.py category --captions $DIFF08_DATA_ROOT/splits/abo_eyewear/test.csv \
  --output-dir results/eval_prompts/<YYYY-MM-DD>_abo_test       # B
python scripts/infer.py --base_model stabilityai/stable-diffusion-xl-base-1.0 \
  --lora_weights <training output_dir> \
  --prompts_file results/eval_prompts/<...>/lora_prompts.txt \
  --base_prompts_file results/eval_prompts/<...>/base_prompts.txt \
  --run_dir results/runs/<YYYY-MM-DD>_<task>_<unit>_<run-id> --seed 0 --num_images 4
```
Then run `embedding_check.py screen` with a threshold taken from P1 (exploratory), plus `memorization_check.py`, writing new output files.

## 7. Resources and approvals

| Step | Estimate | Basis | Approval needed |
|---|---|---|---|
| P1 controls | ~1,600 embeddings on CPU, a few minutes, ~2 GB RAM, no download (cached model) | scaled from the 313-image describe run (69 s) | embedding inference |
| P2 CPU smoke | 6 to 15 min CPU, < 1 GB disk in a temp dir | measured | CPU training/generation on the shared machine |
| P3/P4 SDXL weights | roughly 7 GB (fp16 variant) to 14 GB (default fp32 files) per host; **both** if `train.py` (no `variant`) and `infer.py` (fp16 first) run on one host | approximate published file sizes; verify on host | > 500 MB download; GPU use |
| P4 training memory | **unverified**; SDXL LoRA at 1024 px on a 16 GB T4 needs fp16, gradient checkpointing and batch 1; the default config (`float32`, `mixed_precision: no`) is not a T4 configuration | not measured | GPU use, even free quota |
| P5 paired inference | A: 25 prompts × 4 seeds × 2 models = 200 SDXL images per subject; B: 16 × 4 × 2 = 128 | counts exact; runtime unmeasured | GPU use |
| Data on disk | `$DIFF08_DATA_ROOT` = 419 MB locally (archives included) | measured | none further |

## 8. Dataset and model provenance

| Item | Licence | Source hash (SHA-256) |
|---|---|---|
| DreamBooth dataset, `google/dreambooth` (archived 2024-05-09), `codeload.github.com/google/dreambooth/tar.gz/refs/heads/main` | Repository CC BY 4.0 (authors' photos); Unsplash License for Unsplash subjects, per `references_and_licenses.txt`; `red_cartoon` excluded | archive `10fdb5c01600bb54ed295754318f46fc8d7709cb5a015141b1f4f277d38d8658`; `references_and_licenses.txt` `1e8ac7742141cd3b17c7f39135d6212082bb443e513eede11a462f891aed9e2a`; `prompts_and_classes.txt` `f632a5bdb41c3909ce22a0aefcea14432c0897e8db14ab845e68850af5ada486`; `LICENSE.md` `dca018b777d7bbaad6a295cd35b9653e8ffe014ac8a737292157e1f33b769753` |
| Amazon Berkeley Objects listings and image metadata, `amazon-berkeley-objects.s3.amazonaws.com` | CC BY 4.0, credit "Amazon.com" | `abo-listings.tar` `b7f7ceacb328fa5ab6e143b88e1f948443a877cfc95b67ff09c8ebabd50644e3`; `images/metadata/images.csv.gz` `915263ef354d7a5d3503e899e610082f510c0011cccd5b4dc4f4c5efa86ef539`; `LICENSE-CC-BY-4.0.txt` `419896aea50c15d6e40c5b4baf4bd346f78223b9a354c7357ad00262afdc08ec`; 313 originals hashed per image in the local manifest |
| Local manifests (not committed) | derived | `abo_eyewear.csv` `4c1a972e7239c38d7f39e85d5443e1bccf5d1147c19fe31dfe0694afbe140d80`; `dreambooth_objects.csv` `fdc808295d5b4fdfffe2165aabc3e579d2c5718b5a14c62624b4d7dd833a8167` (match the committed split assignment on 2026-10-26) |
| `google/siglip2-base-patch16-224` | Apache-2.0 | revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`; `model.safetensors` `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`; `config.json` `fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7`; `preprocessor_config.json` `9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc`. Recorded in 2026-10-25 provenance load; historical reports' use of it is inferred |
| CLIP tokenizer for the tiny smoke test | from the cached `dreamlike-art/dreamlike-diffusion-1.0` snapshot, read only | tokenizer files only; no weights used |
| `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M (verify on the host before download) | not downloaded; revision to pin on the host |

Third-party content in images (branding on `can` and `backpack`; people or hands in `backpack`, `clock` and `can`; trademarked frame designs in ABO) needs review before any public image release.

## 9. Proposed shared updates (not applied; for the integration session)

1. `gpu_jobs/fetch_data.sh`: `DIFF-08` case fetching the DreamBooth archive and checking `10fdb5c0…8658` (exact snippet in `SESSION_NOTES_2026-10-25.md` section 7).
2. `docs/audits/GPU_JOBS_FOR_CLAUDE_CODE.md` and `gpu_jobs.json`, DIFF-08:
   - change the blocker from "licensed images absent" to "licensed candidates validated; task decision and GPU approval pending";
   - change the entry point's inference to `infer.py --run_dir <new dir>`.
3. `docs/audits/ISSUES_2026-10-20.md`: add D1 to D3 (D2 high: training stopped at 12.5% of planned steps), the per-image caption split and duplicate-filename hazards (now guarded), and mark L5 actionable.
4. CI: no workflow change needed. The new tests need only numpy/Pillow/pytest and already sit under the CI test path; torch-dependent modules skip.
5. Original checkout: the broken ref `refs/heads/main 2` makes `git fetch` fail in every worktree. The owner should inspect it; it was not touched.

## 10. Remaining limitations

Implementation:
- No development-subject validation path in the trainer (needed for A).
- `train.py` has no `variant` option for the SDXL base, so it downloads the fp32 files. The base revision can be pinned through `model.revision`, but it is `null` in the shipped config.
- `generate_captions.py` and `curate_dataset.py` remain folder-level tools without product identity.
- The tiny-SDXL smoke test predates the `--run_dir` change (P2).

Scientific:
- No threshold validated.
- No image-quality, identity-fidelity or memorization result.
- Embedding similarity is one model's view of small sets.
- dHash false positives on catalogue poses.
- Possible pretraining exposure of public images.
- FID/KID not meaningful at these sizes and not reported.
