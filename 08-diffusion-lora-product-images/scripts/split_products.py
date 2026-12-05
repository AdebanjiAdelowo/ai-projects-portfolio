"""Leakage-aware product-image train/validation/test manifest splitter.

Input CSV requires image_path and product_id. Every product_id is assigned to
exactly one partition. No images are read or copied, and no GPU is needed.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def split_rows(rows, seed=42, val_fraction=0.1, test_fraction=0.2):
    rows = list(rows)
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("Invalid validation/test fractions")
    products, seen_paths = {}, set()
    for row in rows:
        product_id = str(row.get("product_id", "")).strip()
        image_path = str(row.get("image_path", "")).strip()
        if not product_id or not image_path:
            raise ValueError("Every row needs product_id and image_path")
        if image_path in seen_paths:
            raise ValueError(f"Duplicate image_path: {image_path}")
        seen_paths.add(image_path)
        products.setdefault(product_id, []).append(row)
    if len(products) < 3:
        raise ValueError("Need at least three distinct products")
    # Stable hashing avoids dependence on CSV ordering and Python hash seeds.
    order = sorted(products, key=lambda product: hashlib.sha256(
        f"{seed}:{product}".encode()).hexdigest())
    n = len(order)
    n_test = max(1, round(n * test_fraction))
    n_val = max(1, round(n * val_fraction))
    if n_test + n_val >= n:
        raise ValueError("Insufficient distinct products for all partitions")
    assignment = {product: ("test" if i < n_test else
                            "validation" if i < n_test + n_val else "train")
                  for i, product in enumerate(order)}
    partitions = {"train": [], "validation": [], "test": []}
    for row in rows:
        partitions[assignment[str(row["product_id"]).strip()]].append(row)
    return partitions


def validate_no_product_overlap(partitions):
    ids = {name: {row["product_id"] for row in rows}
           for name, rows in partitions.items()}
    if (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or
            ids["validation"] & ids["test"]):
        raise ValueError("Product leakage across partitions")
    return True


def check_image_content(partitions, dhash_threshold=4, colour_threshold=12.0, on_near="error"):
    """Read every image. Byte-identical pictures under different product ids in
    different partitions always raise. Near-duplicates (dHash and colour layout
    both close) crossing partitions raise unless on_near="warn", for manual review
    of false positives. Within one partition they are only reported."""
    from image_hash import fingerprint, near_duplicate_pairs

    items = []
    for name, rows in partitions.items():
        for row in rows:
            key = (name, str(row["product_id"]).strip(), row["image_path"])
            items.append((key, fingerprint(row["image_path"])))
    pairs = [(a, b, d) for a, b, d in near_duplicate_pairs(items, dhash_threshold, colour_threshold)
             if a[1] != b[1]]
    fingerprints = dict(items)
    exact = [(a, b) for a, b, _ in pairs if fingerprints[a]["sha256"] == fingerprints[b]["sha256"]]
    crossing = [(a, b, d) for a, b, d in pairs if a[0] != b[0]]
    report = {"images_checked": len(items), "dhash_threshold": dhash_threshold,
              "colour_threshold": colour_threshold,
              "exact_duplicates_across_products": len(exact),
              "near_duplicates_across_products": len(pairs),
              "near_duplicates_crossing_partitions": len(crossing),
              "examples": [[a[2], b[2], d] for a, b, d in pairs[:10]]}
    exact_crossing = [(a, b) for a, b in exact if a[0] != b[0]]
    if exact_crossing or (crossing and on_near == "error"):
        raise ValueError(f"Image leakage across partitions: {json.dumps(report)}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-metadata", type=Path, default=None,
                        help="Optional train/val-only CSV with file_path, caption, split for the trainer")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--check-image-content", action="store_true",
                        help="Hash every image (SHA-256 + dHash) and reject cross-partition duplicates")
    parser.add_argument("--dhash-threshold", type=int, default=4)
    parser.add_argument("--colour-threshold", type=float, default=12.0)
    parser.add_argument("--near-duplicates", choices=("error", "warn"), default="error",
                        help="warn: report cross-partition near-duplicates for manual review")
    args = parser.parse_args()
    with args.metadata.open(newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"product_id", "image_path"} <= set(reader.fieldnames):
            raise ValueError("CSV must include product_id and image_path")
        fields = reader.fieldnames
        rows = list(reader)
    partitions = split_rows(rows, args.seed, args.validation_fraction, args.test_fraction)
    validate_no_product_overlap(partitions)
    content_report = (check_image_content(partitions, args.dhash_threshold, args.colour_threshold,
                                          args.near_duplicates)
                      if args.check_image_content else "not_checked")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, part in partitions.items():
        with (args.output_dir / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(part)
        summary[name] = {"images": len(part), "products": len({r["product_id"] for r in part})}
    if args.training_metadata is not None:
        if "caption" not in fields:
            raise ValueError("Training metadata requires caption column")
        training_rows = []
        for split_name, label in (("train", "train"), ("validation", "val")):
            for row in partitions[split_name]:
                if not row["caption"].strip():
                    raise ValueError("Empty training caption")
                training_rows.append({"file_path": row["image_path"],
                                      "caption": row["caption"], "split": label})
        args.training_metadata.parent.mkdir(parents=True, exist_ok=True)
        with args.training_metadata.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["file_path", "caption", "split"])
            writer.writeheader()
            writer.writerows(training_rows)
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps({"seed": args.seed, "partitions": summary,
                    "image_content_check": content_report}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
