"""Embedding-based near-copy screen with descriptive statistics and copy controls (CPU).

dHash cannot separate catalogue photos of *different* products shot in the same
standard pose on white (ABO eyewear: 71 cross-product pairs within 4 bits, all
false positives on visual review). This script compares image embeddings instead.

Status of thresholds: EXPLORATORY. No threshold here is a validated
copy-detection threshold. A flag is a lead for human review; an image that is
not flagged is NOT evidence that it is free of memorization (semantic copying,
partial copies and copies of images outside the reference set are not detected).

Commands
  describe  Same-product vs different-product similarity on a curated CSV.
            Descriptive only. Products listed in --holdout-csv are refused, so
            held-out products are never used to choose anything; describing all
            products requires --include-holdout-products and is labelled so.
  controls  Development-only calibration controls. For each development image:
            known copy (the file itself), transformed copies (JPEG, resize, crop,
            flip, rotation, brightness) and distinct images (leave-one-out nearest
            other image, split into same product / different product). Reports
            detection and false-flag rates over a threshold grid.
  screen    For each generated image, nearest reference image and an exploratory
            flag at a threshold chosen from `controls` on development data.

Model: L2-normalised image features from google/siglip2-base-patch16-224
(Apache-2.0), pinned to --revision and loaded with local_files_only unless
--allow-download is given. Model, processor and file hashes are recorded in
every report.

Examples:
  python scripts/embedding_check.py controls --metadata dev.csv --holdout-csv test.csv --output runs/controls.json
  python scripts/embedding_check.py screen --generated runs/r1 --training-csv train.csv --threshold 0.97 \
      --output runs/r1_screen.json
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

DEFAULT_MODEL = "google/siglip2-base-patch16-224"
# Snapshot present in the shared HF cache on 2026-10-25 (refs/main). The
# 2026-10-25 descriptive measurements were made before revisions were recorded;
# this was the only cached snapshot, so they very likely used it (inferred).
DEFAULT_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
PROVENANCE_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
THRESHOLD_STATUS = ("exploratory: not a validated copy-detection threshold; flags are leads for human "
                    "review and unflagged images are not shown to be free of memorization")


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def model_file(model_id, revision, filename):
    """Local path of a model file, from a local directory or the HF cache (no network)."""
    if Path(model_id).is_dir():
        path = Path(model_id) / filename
        return str(path) if path.exists() else None
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, filename, revision=revision)
    return path if isinstance(path, str) else None


def load_embedder(model_id=DEFAULT_MODEL, revision=DEFAULT_REVISION, local_files_only=True, batch_size=16):
    """Returns (embed, provenance). embed takes image paths or PIL images."""
    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision,
                                                   local_files_only=local_files_only)
    model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=local_files_only).eval()
    files, snapshots = {}, set()
    for name in PROVENANCE_FILES:
        path = model_file(model_id, revision, name)
        files[name] = sha256_file(path) if path else None
        if path and Path(path).parent.parent.name == "snapshots":  # HF cache: snapshots/<commit>/file
            snapshots.add(Path(path).parent.name)
    # transformers 5 no longer sets config._commit_hash; fall back to the cache snapshot.
    resolved = getattr(model.config, "_commit_hash", None) or (snapshots.pop() if len(snapshots) == 1 else None)
    if revision and len(revision) == 40 and resolved and resolved != revision:
        raise ValueError(f"Loaded commit {resolved} but --revision {revision} was requested")
    provenance = {
        "model_id": model_id, "revision_requested": revision, "resolved_commit": resolved,
        "local_files_only": local_files_only, "model_class": type(model).__name__,
        "processor_class": type(processor).__name__,
        "processor_config_sha256": hashlib.sha256(
            json.dumps(processor.to_dict(), sort_keys=True, default=str).encode()).hexdigest(),
        "files_sha256": files, "transformers": transformers.__version__, "torch": torch.__version__,
    }

    def embed(items):
        out = []
        for i in range(0, len(items), batch_size):
            images = [x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")
                      for x in items[i:i + batch_size]]
            with torch.no_grad():
                features = model.get_image_features(**processor(images=images, return_tensors="pt"))
            features = getattr(features, "pooler_output", features)
            out.append(torch.nn.functional.normalize(features.float(), dim=-1).numpy())
        return np.concatenate(out)

    return embed, provenance


# ── Descriptive statistics ────────────────────────────────────────────────────

def summary(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {"n": int(values.size), "min": float(values.min()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def describe(embeddings, product_ids):
    """Same-product vs different-product cosine similarity. Descriptive only."""
    sims = embeddings @ embeddings.T
    ids = np.asarray(product_ids)
    same = ids[:, None] == ids[None, :]
    upper = np.triu(np.ones_like(same, dtype=bool), k=1)
    within, across = sims[same & upper], sims[~same & upper]
    i, j = np.unravel_index(np.where(~same & upper, sims, -np.inf).argmax(), sims.shape)
    return {"within_product": summary(within), "across_products": summary(across),
            "closest_different_products": [int(i), int(j)],
            "max_same_product_similarity": float(within.max()) if within.size else None,
            "max_different_product_similarity": float(across.max()) if across.size else None,
            "thresholds_status": "none derived; " + THRESHOLD_STATUS}


def holdout_products(paths):
    products = set()
    for path in paths or []:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            products |= {r["product_id"] for r in csv.DictReader(handle)}
    return products


def check_development_only(rows, holdout, allow_holdout=False):
    leaked = sorted({r["product_id"] for r in rows} & holdout)
    if leaked and not allow_holdout:
        raise ValueError(f"{len(leaked)} held-out products in the input (e.g. {leaked[0]}); calibration "
                         "must use development products only")
    return leaked


# ── Copy controls ─────────────────────────────────────────────────────────────

def jpeg(image, quality=60):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def make_controls(image):
    """Deterministic transformed copies of one image (name -> PIL image)."""
    image = image.convert("RGB")
    w, h = image.size
    crop = image.crop((round(w * 0.05), round(h * 0.05), round(w * 0.95), round(h * 0.95)))
    return {
        "jpeg_q60": jpeg(image),
        "resize_50pct": image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.LANCZOS),
        "center_crop_90pct": crop.resize((w, h), Image.Resampling.LANCZOS),
        "hflip": image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "rotate_5deg": image.rotate(5, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255)),
        "brightness_115pct": ImageEnhance.Brightness(image).enhance(1.15),
    }


def leave_one_out_nearest(embeddings):
    sims = embeddings @ embeddings.T
    np.fill_diagonal(sims, -np.inf)
    nearest = sims.argmax(axis=1)
    return nearest, sims[np.arange(len(nearest)), nearest]


def control_rates(copy_sims, copy_hits_source, distinct_same, distinct_different, thresholds):
    """Rates over a threshold grid.

    copy_sims[name]: similarity of each transformed copy to its nearest reference;
    copy_hits_source[name]: whether that nearest reference is the copy's source.
    A copy counts as detected at t when it matches its own source with sim >= t.
    distinct_*: leave-one-out nearest similarity of real, distinct images.
    """
    rows = []
    for t in thresholds:
        row = {"threshold": round(float(t), 4)}
        for name, sims in copy_sims.items():
            row[f"detected_{name}"] = float(np.mean((np.asarray(sims) >= t) & np.asarray(copy_hits_source[name])))
        for label, values in (("same_product", distinct_same), ("different_product", distinct_different)):
            values = np.asarray(values, dtype=float)
            row[f"false_flag_{label}"] = float(np.mean(values >= t)) if values.size else None
        rows.append(row)
    return rows


def lowest_threshold_without_false_flags(rates, key):
    candidates = [r for r in rates if r[key] is not None and r[key] == 0.0]
    return min(candidates, key=lambda r: r["threshold"]) if candidates else None


def run_controls(embed, paths, product_ids, thresholds):
    references = embed(paths)
    names, copies, sources = None, [], []
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            variants = {"known_copy": image.convert("RGB"), **make_controls(image)}
        names = list(variants)
        copies.extend(variants.values())
        sources.extend([index] * len(variants))
    copy_embeddings = embed(copies)
    sims = copy_embeddings @ references.T
    nearest = sims.argmax(axis=1)
    best = sims[np.arange(len(nearest)), nearest]
    per_type = {n: np.arange(len(copies)) % len(names) == k for k, n in enumerate(names)}
    copy_sims = {n: best[mask] for n, mask in per_type.items()}
    hits = {n: (nearest == np.asarray(sources))[mask] for n, mask in per_type.items()}
    loo, loo_sims = leave_one_out_nearest(references)
    ids = np.asarray(product_ids)
    same = ids[loo] == ids
    rates = control_rates(copy_sims, hits, loo_sims[same], loo_sims[~same], thresholds)
    return {
        "copy_similarity": {n: summary(v) for n, v in copy_sims.items()},
        "copy_nearest_is_source": {n: float(np.mean(v)) for n, v in hits.items()},
        "distinct_nearest_same_product": summary(loo_sims[same]),
        "distinct_nearest_different_product": summary(loo_sims[~same]),
        "rates": rates,
        "lowest_threshold_no_false_flags_same_product":
            lowest_threshold_without_false_flags(rates, "false_flag_same_product"),
        "lowest_threshold_no_false_flags_different_product":
            lowest_threshold_without_false_flags(rates, "false_flag_different_product"),
    }


def screen(generated_embeddings, training_embeddings, threshold):
    sims = generated_embeddings @ training_embeddings.T
    nearest = sims.argmax(axis=1)
    best = sims[np.arange(len(nearest)), nearest]
    return nearest, best, best >= threshold


def read_csv(path, column_options=("image_path", "file_path"), split_filter=None):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        column = next((c for c in column_options if c in (reader.fieldnames or [])), None)
        if column is None:
            raise ValueError(f"{path} needs one of {column_options}")
        rows = [r for r in reader if split_filter is None or r.get("split", "train") in split_filter]
    return rows, column


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    des = sub.add_parser("describe")
    des.add_argument("--metadata", type=Path, required=True)
    des.add_argument("--include-holdout-products", action="store_true",
                     help="Allow held-out products; the report is then labelled as including them")
    con = sub.add_parser("controls")
    con.add_argument("--metadata", type=Path, required=True, help="Development products only")
    con.add_argument("--thresholds", type=float, nargs=3, default=(0.80, 1.0, 0.005),
                     metavar=("START", "STOP", "STEP"))
    for p in (des, con):
        p.add_argument("--holdout-csv", type=Path, action="append", default=[],
                       help="CSV(s) of held-out products (e.g. splits/test.csv); repeatable")
    scr = sub.add_parser("screen")
    scr.add_argument("--generated", type=Path, required=True)
    scr.add_argument("--training-csv", type=Path, required=True)
    scr.add_argument("--threshold", type=float, required=True,
                     help="Exploratory; chosen from `controls` on development data")
    for p in (des, con, scr):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--revision", default=DEFAULT_REVISION)
        p.add_argument("--allow-download", action="store_true",
                       help="Permit fetching the model; default loads from local files only")
        p.add_argument("--output", type=Path, required=True, help="New file; never overwritten")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; reports are never overwritten")
    if args.command in ("describe", "controls"):
        rows, column = read_csv(args.metadata)
        holdout = holdout_products(args.holdout_csv)
        leaked = check_development_only(rows, holdout,
                                        allow_holdout=getattr(args, "include_holdout_products", False))
        if args.command == "controls" and not holdout:
            raise ValueError("controls needs --holdout-csv so held-out products can be excluded")
    embed, provenance = load_embedder(args.model, args.revision, local_files_only=not args.allow_download)

    report = {"command": args.command, "embedding_model": provenance}
    if args.command == "describe":
        paths = [r[column] for r in rows]
        result = describe(embed(paths), [r["product_id"] for r in rows])
        result["closest_different_products"] = [paths[k] for k in result["closest_different_products"]]
        report |= result | {"status": "descriptive", "images": len(paths),
                            "products": len({r["product_id"] for r in rows}),
                            "includes_holdout_products": ("unknown: no --holdout-csv given" if not holdout
                                                          else bool(leaked)),
                            "holdout_checked_against": [str(p) for p in args.holdout_csv]}
    elif args.command == "controls":
        start, stop, step = args.thresholds
        thresholds = np.round(np.arange(start, stop + step / 2, step), 6)
        report |= run_controls(embed, [r[column] for r in rows], [r["product_id"] for r in rows], thresholds)
        report |= {"status": "exploratory_development_only", "thresholds_status": THRESHOLD_STATUS,
                   "images": len(rows), "products": len({r["product_id"] for r in rows}),
                   "holdout_checked_against": [str(p) for p in args.holdout_csv]}
    else:
        rows, column = read_csv(args.training_csv, split_filter=("train", ""))
        training = [r[column] for r in rows]
        generated = sorted(str(p) for p in args.generated.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        nearest, best, flagged = screen(embed(generated), embed(training), args.threshold)
        report |= {"status": "exploratory_screen", "threshold": args.threshold,
                   "thresholds_status": THRESHOLD_STATUS, "generated": len(generated),
                   "training": len(training), "flagged": int(flagged.sum()),
                   "per_image": [{"generated": g, "nearest_training": training[n],
                                  "cosine": round(float(s), 4), "flagged": bool(f)}
                                 for g, n, s, f in zip(generated, nearest, best, flagged)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_image", "rates")}, indent=2,
                     default=str))


if __name__ == "__main__":
    main()
