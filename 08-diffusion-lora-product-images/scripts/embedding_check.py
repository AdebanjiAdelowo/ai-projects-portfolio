"""Embedding-based memorization screen and threshold calibration (CPU).

dHash cannot separate catalogue photos of *different* products shot in the same
standard pose on white (ABO eyewear: 71 cross-product pairs within 4 bits, all
false positives on visual review), so it cannot tell a memorized copy from a
plausible new image. This script compares image embeddings instead.

calibrate: on a curated CSV (product_id, image_path), report cosine similarity
  between views of the same product and between different products, and two
  task-specific memorization thresholds:
  - threshold_identity_task = max similarity between two views of the *same*
    product. Identity generations should resemble the subject, so only an image
    closer to one training photo than any two real views are is a likely copy.
  - threshold_category_task = max similarity between two *different* products.
    For held-out products, an image closer than that to one training image is
    closer than any two distinct real products are.
screen: for each generated image, report the nearest training image and flag it
  when its similarity reaches the threshold.

Embeddings are L2-normalised image features from a local vision model
(default: google/siglip2-base-patch16-224, Apache-2.0; load from the HF cache
with HF_HUB_OFFLINE=1). Flags are a screen for human review, not a verdict.

Examples:
  python scripts/embedding_check.py calibrate --metadata data/curated.csv --output results/calibration.json
  python scripts/embedding_check.py screen --generated results/infer --training-csv data/splits/train.csv \
      --threshold 0.93 --output results/memorization_embedding.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "google/siglip2-base-patch16-224"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def load_embedder(model_id=DEFAULT_MODEL, batch_size=16):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()

    def embed(paths):
        out = []
        for i in range(0, len(paths), batch_size):
            images = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            with torch.no_grad():
                features = model.get_image_features(**processor(images=images, return_tensors="pt"))
            features = getattr(features, "pooler_output", features)
            out.append(torch.nn.functional.normalize(features.float(), dim=-1).numpy())
        return np.concatenate(out)

    return embed


def calibrate(embeddings, product_ids):
    """Same-product vs different-product cosine similarity summary."""
    sims = embeddings @ embeddings.T
    ids = np.asarray(product_ids)
    same = ids[:, None] == ids[None, :]
    upper = np.triu(np.ones_like(same, dtype=bool), k=1)
    within, across = sims[same & upper], sims[~same & upper]

    def summary(values):
        if values.size == 0:
            return None
        return {"n": int(values.size), "min": float(values.min()), "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)), "max": float(values.max())}

    i, j = np.unravel_index(np.where(~same & upper, sims, -np.inf).argmax(), sims.shape)
    return {"within_product": summary(within), "across_products": summary(across),
            "closest_different_products": [int(i), int(j)],
            "threshold_identity_task": float(within.max()) if within.size else None,
            "threshold_category_task": float(across.max()) if across.size else None}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--metadata", type=Path, required=True)
    scr = sub.add_parser("screen")
    scr.add_argument("--generated", type=Path, required=True)
    scr.add_argument("--training-csv", type=Path, required=True)
    scr.add_argument("--threshold", type=float, required=True,
                     help="calibrate's threshold_identity_task or threshold_category_task")
    for p in (cal, scr):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    embed = load_embedder(args.model)

    if args.command == "calibrate":
        rows, column = read_csv(args.metadata)
        paths = [r[column] for r in rows]
        report = calibrate(embed(paths), [r["product_id"] for r in rows])
        report["closest_different_products"] = [paths[k] for k in report["closest_different_products"]]
        report.update(status="measured", model=args.model, images=len(paths),
                      products=len({r["product_id"] for r in rows}))
    else:
        rows, column = read_csv(args.training_csv, split_filter=("train", ""))
        training = [r[column] for r in rows]
        generated = sorted(str(p) for p in args.generated.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        nearest, best, flagged = screen(embed(generated), embed(training), args.threshold)
        report = {"status": "measured", "model": args.model, "threshold": args.threshold,
                  "generated": len(generated), "training": len(training), "flagged": int(flagged.sum()),
                  "per_image": [{"generated": g, "nearest_training": training[n], "cosine": round(float(s), 4),
                                 "flagged": bool(f)} for g, n, s, f in zip(generated, nearest, best, flagged)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
