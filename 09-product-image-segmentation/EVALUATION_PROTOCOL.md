# Held-out evaluation protocol (frozen 2026-10-24)

All choices below were fixed after inspecting the data and running the label-free
baselines, and before any BiRefNet result on the set was computed (apart from a
two-row smoke test of the code path, which is not reported). Changing any of them
makes a new protocol version.

## Dataset

| Field | Value |
|---|---|
| Name | [finegrain/finegrain-product-masks-lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) |
| Revision | `17c618f809f87091e35533e0c4dacda065448d7d` |
| File | `data/test-00000-of-00001.parquet`, 118 MB, SHA-256 `09523852fe7b22f2f4c356ee209cd5384e18ecefdf512658e95ae1b0c7c42ad3` |
| Licence | MIT, per the dataset card. The card does not state where the 50 user-generated photos come from, so photo-level provenance is unverified. |
| Size | 120 (image, mask) rows, 103 distinct images, test split only |
| Local copy | `python scripts/prepare_finegrain.py` writes `data/finegrain_lite_v2/` (git-ignored) and refuses a non-empty directory; images and masks are never committed |
| Input integrity | Manifest version 2 records the SHA-256 of every exported file (images byte for byte; masks as the re-encoded binary PNGs). `evaluate_heldout.py` verifies the pinned dataset fields and every scored file before loading any model, and scores the verified bytes. |

### What a mask means

Inspection of the masks (contact sheets of every multi-mask image and the closest
near-duplicate pairs) showed that **each mask marks one chosen object, not all
foreground**:

- 16 images carry 2 or 3 masks, one per product (a bottle and its dropper; a
  perfume and its box). Within an image the masks are disjoint, except one nested
  pair: rows 68 and 69 are the same photo, one masking the model wearing a dress
  and the other only the dress.
- Hands holding a product are background.
- For clothes on a hanger, rows 51 and 57 mask the hanger only.
- Rows 96 and 97 are near-identical shelf photos (different files, 15 of 256
  dHash bits apart) with a different plush toy masked in each.

The dataset publisher built it as part of a test set for a box-prompted
segmenter, and evaluated unconditional background removers on it with box
guidance (RMBG-1.4 cropped to the box plus 5% margin; BiRefNet with box
guidance) ([model card](https://huggingface.co/finegrain/finegrain-box-segmenter)).
An unconditional model run on the whole image cannot know which object is
meant, so a whole-image score mostly measures that ambiguity.

### Other checks

- Every mask has its image's exact size. No image carries an EXIF rotation
  (orientation absent or 1), so no transposition is needed.
- Masks are strictly binary (0 or 255; no soft pixels). Matting metrics
  (gradient, connectivity) are not meaningful and are not reported. MAE is
  reported because it penalises soft predictions.
- Images range up to 3024x3024 (12.2 MP). No category or style label (user photo,
  lifestyle, packshot) is distributed.

### Training overlap

- BiRefNet general weights (`ZhengPeng7/BiRefNet` @ `e2bf8e4`, 2026-02-04): the
  upstream README lists DIS5K-TR, DIS-TEs, DUTS-TR/TE, HRSOD-TR/TE, UHRSD-TR/TE,
  HRS10K-TR/TE, P3M-10k and TR-humans as training data. Finegrain's set is not
  listed. This rules out DIS5K, DUTS, HRSOD, UHRSD and HRS10K as held-out sets for
  this model; the project README previously recommended DIS5K.
- Residual risk: the listed training sets are what the README states; the weights
  were last updated after this dataset's release (2024-08-29) and image-level
  overlap with web-scraped training data cannot be ruled out.
- Nothing in this project trains on the set, tunes on it or selects checkpoints
  with it.

## Protocol

| Choice | Value |
|---|---|
| Primary protocol `box` | Each method sees the crop given by the target mask's tight box grown by 5% of its width/height per side (clipped to the image). The crop prediction is pasted into an all-background mask and scored on the full image. Every method gets the same box. Unit: row (120). |
| Diagnostic protocol `full` | Each distinct image is segmented whole and scored against the union of its masks. Unit: distinct image (103). Reported as target ambiguity, not accuracy. |
| Threshold | 0.5 for all binary metrics; never tuned |
| Refinement | None (raw model output) |
| Metrics | IoU, Dice, precision, recall at 0.5; boundary F1 with a tolerance of 0.75% of the image diagonal (Euclidean distance transform); MAE of the soft prediction; fraction of pixels with prediction in (0.1, 0.9) as a model-uncertainty indicator; wall-clock latency per unit |
| Grouping | Rows sharing image bytes, or images within 20 dHash bits (only rows 96/97), form one cluster: 102 clusters. Threshold set by inspection before any model ran. |
| Uncertainty | Mean over units, 95% percentile interval from a cluster bootstrap (2,000 draws, seed 0). Comparisons use per-unit paired differences, resampled the same way. |

### Baselines (label-free, deterministic)

- `box_fill`: every pixel of the crop is foreground (in `full`, the whole image).
- `center_rectangle`: centred rectangle covering 70% of each side of the crop.
- `grabcut`: OpenCV GrabCut, 5 iterations, initialised with the target box
  inside the crop, run at 512 px on the long side, RNG seed 0.

## Commands

```bash
uv sync --group dev --extra model --extra data
python scripts/prepare_finegrain.py --out data/finegrain_lite_v2   # 118 MB, cached
python scripts/evaluate_heldout.py --protocol box \
  --methods box_fill center_rectangle grabcut --output results/finegrain_box_baselines_v1.json
python scripts/evaluate_heldout.py --protocol full \
  --methods box_fill center_rectangle --output results/finegrain_full_baselines_v1.json
# BiRefNet: see SESSION_NOTES_2026-10-24.md for status and the exact command
```
