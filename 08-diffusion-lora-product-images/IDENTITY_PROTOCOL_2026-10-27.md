# Subject identity personalization protocol

Status update verified on 2026-11-28. The owner-approved GPU pipeline smoke
completed on 2026-11-08 for the development subject `robot_toy`. Four initial
updates, a two-update resume, and four paired smoke images were verified.
The frozen roles and full evaluation plan below still require a development
protocol freeze. Historical execution restrictions describe the preparation
stage on October 27.
[GPU smoke evidence](results/identity_gpu_smoke_2026-11-08/execution_record.json)

## Decision and scope

The owner selected **one adapter per object** on 2026-10-27. The question is
whether an adapter trained on its subject's own photos preserves that subject
in new prompted scenes compared with the base model given a class-only prompt.
This is not zero-shot reproduction of unseen identities. Task selection approves
protocol preparation, not training, generation, embedding inference or downloads.

## Frozen subject roles

`configs/identity_subject_registry_v1.json` records 20 previously validated
DreamBooth objects and 107 image hashes, with relative paths, class nouns,
attributions and source URLs. No image bytes or local absolute paths are committed.
The preparation tool checked every cached image against its existing metadata.
Integrity checks do not independently establish source licensing or authenticity.

There are ten development and ten final subjects. `pink_sunglasses` is deliberately
reserved as the final eyewear case; this is task-motivated, not random. Remaining
subjects are ordered by SHA-256 of `20261027:subject`; the first ten are development.
The split is not stratified by class/licence and uses no generated-image outcome.

Development: `backpack_dog`, `berry_bowl`, `clock`, `fancy_boot`,
`grey_sloth_plushie`, `monster_toy`, `rc_car`, `robot_toy`, `teapot`, `vase`.

Final: `backpack`, `bear_plushie`, `can`, `candle`, `colorful_sneaker`, `duck_toy`,
`pink_sunglasses`, `poop_emoji`, `shiny_sneaker`, `wolf_plushie`.

Historical descriptive embedding analysis included every subject. These roles
prevent subsequent tuning on final subjects; they do not make the final images
previously unseen or rule out exposure during SDXL pretraining.

## Adaptation and selection

- Each adapter receives only its own subject's 4-6 photos, with flips disabled.
- Final subjects are excluded from protocol tuning, but provide their own
  adaptation images to their own adapter after a fixed protocol is approved.
- Prepared metadata has only `train` rows. Do not use another subject's photos as
  validation for an adapter trained on a different identity. The existing loader
  supports no validation split; no validation-loss checkpoint selection is implied.
- Choose and commit a fixed step budget and all numerical settings using
  development subjects only, before adapting/evaluating any final subject.
- Candidate settings, a pinned base-model revision, platform and resource budget
  remain unset. Preparation emits a request, not an executable training YAML.
- The tool deliberately refuses preparing final subjects at this stage.
- `robot_toy` (5 CC BY 4.0 views) is the prepared development example. No model
  has processed its prepared inputs during this step.

## Paired evaluation plan, not executed

Use the unchanged 25 DreamBooth templates and pair seeds 0-3 between base and LoRA.
The adapter prompt names `sks` plus class; the base prompt uses class only. The
same pinned base revision and generation settings must be used for both.
Templates 0-19 measure scene generalization; 20-24 (red, purple, shiny, wet,
cube-shaped) deliberately alter attributes and are separate secondary stress tests.
The full plan would yield 100 pairs per subject, not 100 independent subjects.

Primary evidence should be blind human identity/prompt-adherence ratings under
a frozen rubric, hidden model labels and deterministic presentation randomization,
with rater agreement. The rubric and rater sample are not finalized yet. Automated
image/text similarities are secondary, unvalidated proxies. High similarity alone
does not demonstrate identity preservation. Report failures rather than discarding
unfavorable images.

Execute copy/transformation controls on development subjects only, after inference
approval, and review flags against training photos. An unflagged image is not
proved non-memorized. Summarize paired differences per subject; prompts, views and
seeds are dependent, so uncertainty must not treat them as independent products.
No FID claim is planned. Metrics, human rubric, failure policy and numerical
settings need a versioned freeze before execution. This document freezes the
task/subject roles, not a complete executable experiment pre-registration.

## Reproduce preparation, no model

From the project directory with existing cached data:

```bash
DATASET_ROOT="$HOME/datasets/diff08/dreambooth/src/dreambooth-main/dataset"
METADATA="$HOME/datasets/diff08/manifests/dreambooth_objects.csv"
OUT=$(mktemp -d)
python scripts/prepare_identity_protocol.py freeze \
  --metadata "$METADATA" --image-root "$DATASET_ROOT" \
  --output "$OUT/registry.json"
cmp "$OUT/registry.json" configs/identity_subject_registry_v1.json

# RUN must be a new path. This prepares inputs, not a training execution.
python scripts/prepare_identity_protocol.py prepare-development \
  --registry configs/identity_subject_registry_v1.json \
  --metadata "$METADATA" --image-root "$DATASET_ROOT" \
  --subject robot_toy --run-dir outputs/identity_dev_robot_toy_NEW
```

The stdlib-only tool creates `metadata.csv`, paired prompt files, a final-subject
ID CSV for exclusions, and `request.json` with file hashes. Existing requests
cannot be overwritten. Inputs reference cached images in place; photos are not
copied. Output inside the source image directory is refused.

After platform/budget approval, review the numerical configuration and pin the
same SDXL revision in training and inference before requesting execution approval.
The base pipeline is about 7 GB and is not cached locally. Do not download it
or run the GPU runbook, trainer, inference or embedding controls at this stage.

## Checks and limits

Synthetic tests cover deterministic/complete roles, overlaps, omissions, repeated
IDs, swapped assignments, corruption, root escapes, unvetted licence categories,
single-subject inputs, final preparation refusal, changed inventories and exclusive
writes. Synthetic integrity bytes are not fabricated scientific images/results.
The actual cached inventory was verified and one development request prepared
without torch, image embeddings, model weights, training or generation.

Limits: few views, only one final eyewear subject, letterbox bars in one sunglasses
photo, public images with uncertain model exposure, few final subjects, and no
human-calibrated identity metric. No scientific success or readiness is claimed.

Validation on 2026-10-27: 16 new synthetic tests passed. The complete lightweight
Project 08 suite, explicitly excluding `test_train_smoke.py`, passed 65 tests
with one module skipped (`test_dataset_loader.py`, torch absent). The repository
CI lint gate passed. No model or optional training stack was installed. Registry
SHA-256: `2edac98a465b070bf4256867f631aec8e25a9af8749e86d08f251124cd420285`.
Roles contain 54 development and 53 final images. The ignored robot_toy request's
four input-file hashes and 25 prompt pairs were checked; execution remains
`NOT_STARTED`. Existing data and historical result files are unchanged.
