# Status of the files in this directory

Measured on CPU on 2026-10-24/25. The JSON files are kept unchanged as recorded.

| File | Status |
|---|---|
| `*.validation.json`, `abo_eyewear.summary.json`, `abo_eyewear_split_manifest.json`, `abo_eyewear_split_assignment.json` | Measured data checks (licence, readability, size, captions, duplicates, product-disjoint split). |
| `dreambooth_objects.embedding_calibration.json`, `abo_eyewear.embedding_calibration.json` | **Descriptive statistics only.** See below. |

## The two embedding calibration files

- **Exploratory thresholds.** The fields `threshold_identity_task` and
  `threshold_category_task` are the maximum observed same-product and
  different-product cosine similarities. They are **not validated
  copy-detection thresholds**. They were not tested against known copies,
  transformed copies or distinct-image controls, and must not be used to
  declare images memorized or free of memorization.
- **Held-out products included.** Both files were computed on **all** products:
  the four ABO test frame designs (`naivo-all`, `obsidian-ob06`,
  `obsidian-ob10`, `poecent-sports-sunglasses`) and every DreamBooth subject,
  of which no development/test subject split exists yet. Do not select any
  threshold or setting from them.
- **Model revision inferred.** They record the model name
  `google/siglip2-base-patch16-224` but no revision. The only snapshot in the
  local Hugging Face cache at the time was
  `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` (model.safetensors SHA-256
  `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`), so they
  very likely used it. That is an inference, not a recorded fact.
- **Valid reading.** On this embedding model and these small sets, DreamBooth
  subjects are well separated (different-subject similarity max 0.845) and ABO
  frame designs are not (different-frame max 0.981, above the same-frame
  median 0.863).

## Replacement procedure (PENDING; not run, needs embedding-model inference)

`scripts/embedding_check.py controls` calibrates on development products only.
It refuses any product listed in `--holdout-csv`, pins and records the model
revision and file hashes, and reports detection rates for known and
transformed copies against false-flag rates for distinct images. Its output is
still labelled exploratory.

```bash
HF_HUB_OFFLINE=1 python scripts/embedding_check.py controls \
  --metadata $DIFF08_DATA_ROOT/splits/abo_eyewear/train.csv \
  --holdout-csv $DIFF08_DATA_ROOT/splits/abo_eyewear/test.csv \
  --output results/data_validation_<date>/abo_dev_controls.json
```

DreamBooth needs a development/test subject split first, which depends on the
pending task decision.
