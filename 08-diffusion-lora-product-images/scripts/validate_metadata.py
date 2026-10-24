"""Validate a curated product-image CSV before splitting or training (CPU, Pillow only).

Checks provenance, image readability and size, captions, duplicates and the number
of views per product. Errors make the exit status non-zero; warnings are for manual
review. Nothing is modified.

Required columns: product_id, image_path, caption, source, license, attribution.

Example:
  python scripts/validate_metadata.py --metadata data/curated_products.csv \
      --trigger "sks" --class-noun "sunglasses" --min-side 768 --output data/validation_report.json
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_hash import fingerprint, near_duplicate_pairs  # noqa: E402

REQUIRED = ("product_id", "image_path", "caption", "source", "license", "attribution")
# Licences whose terms have been checked for training and for publishing derived images.
DEFAULT_LICENSES = ("CC-BY-4.0", "CC0-1.0", "Unsplash")
# CLIP truncates at 77 BPE tokens; words are a conservative proxy without a tokenizer.
MAX_CAPTION_WORDS = 50


def validate(rows, allowed_licenses=DEFAULT_LICENSES, trigger=None, class_noun=None, min_side=512,
             min_views=1, dhash_threshold=4, colour_threshold=12.0):
    errors, warnings = [], []
    if not rows:
        return {"status": "error", "errors": ["No rows"], "warnings": []}
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        return {"status": "error", "errors": [f"Missing columns: {missing}"], "warnings": []}

    seen_paths, items, views = set(), [], collections.Counter()
    sizes = {}
    for line, row in enumerate(rows, start=2):
        where = f"row {line} ({row.get('image_path')})"
        empty = [c for c in REQUIRED if not str(row.get(c, "")).strip()]
        if empty:
            errors.append(f"{where}: empty {empty}")
            continue
        if row["license"] not in allowed_licenses:
            errors.append(f"{where}: licence {row['license']!r} not in {list(allowed_licenses)}")
        if row["image_path"] in seen_paths:
            errors.append(f"{where}: duplicate image_path")
            continue
        seen_paths.add(row["image_path"])
        caption = row["caption"]
        if trigger and trigger not in caption.split():
            errors.append(f"{where}: caption lacks trigger token {trigger!r}")
        if class_noun and class_noun not in caption:
            warnings.append(f"{where}: caption lacks class noun {class_noun!r}")
        if len(caption.split()) > MAX_CAPTION_WORDS:
            warnings.append(f"{where}: caption has {len(caption.split())} words; CLIP keeps 77 tokens")
        try:
            with Image.open(row["image_path"]) as image:
                image.verify()
            with Image.open(row["image_path"]) as image:
                sizes[row["image_path"]] = image.size
        except Exception as exc:  # unreadable or truncated file
            errors.append(f"{where}: unreadable image ({exc.__class__.__name__}: {exc})")
            continue
        if min(sizes[row["image_path"]]) < min_side:
            errors.append(f"{where}: short side {min(sizes[row['image_path']])} < {min_side}")
        views[row["product_id"]] += 1
        items.append(((row["product_id"], row["image_path"]), fingerprint(row["image_path"])))

    for product, count in sorted(views.items()):
        if count < min_views:
            errors.append(f"product {product}: {count} readable images < {min_views}")

    fingerprints = dict(items)
    pairs = near_duplicate_pairs(items, dhash_threshold, colour_threshold)
    across, within = [], []
    for a, b, distance in pairs:
        exact = fingerprints[a]["sha256"] == fingerprints[b]["sha256"]
        record = {"a": a[1], "b": b[1], "dhash_distance": distance, "exact": exact}
        (across if a[0] != b[0] else within).append(record)
    for record in across:
        # The same picture under two product ids defeats any product-level split.
        errors.append(f"near-duplicate across products: {record}")
    for record in within:
        warnings.append(f"near-duplicate within a product (wasted view?): {record}")

    captions = collections.Counter(r["caption"] for r in rows if r.get("caption"))
    return {
        "status": "error" if errors else "ok",
        "rows": len(rows), "products": len(views), "images_readable": len(items),
        "views_per_product": {"min": min(views.values(), default=0), "max": max(views.values(), default=0)},
        "distinct_captions": len(captions),
        "licenses": dict(collections.Counter(r.get("license") for r in rows)),
        "sources": dict(collections.Counter(r.get("source") for r in rows)),
        "near_duplicates_across_products": len(across),
        "near_duplicates_within_products": len(within),
        "errors": errors, "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--allowed-licenses", nargs="+", default=list(DEFAULT_LICENSES))
    parser.add_argument("--trigger", default=None, help="Token every caption must contain")
    parser.add_argument("--class-noun", default=None)
    parser.add_argument("--min-side", type=int, default=512)
    parser.add_argument("--min-views", type=int, default=1)
    parser.add_argument("--dhash-threshold", type=int, default=4)
    parser.add_argument("--colour-threshold", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    with args.metadata.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    report = validate(rows, args.allowed_licenses, args.trigger, args.class_noun, args.min_side,
                      args.min_views, args.dhash_threshold, args.colour_threshold)
    report["metadata"] = str(args.metadata)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("errors", "warnings")}, indent=2))
    for message in report["errors"][:20]:
        print("ERROR", message, file=sys.stderr)
    print(f"{len(report['errors'])} errors, {len(report['warnings'])} warnings", file=sys.stderr)
    sys.exit(1 if report["errors"] else 0)


if __name__ == "__main__":
    main()
