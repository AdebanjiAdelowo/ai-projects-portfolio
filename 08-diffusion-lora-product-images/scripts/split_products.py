"""Leakage-aware product-image train/validation/test manifest splitter.

Input CSV requires image_path and product_id. Every product_id is assigned to
exactly one partition. No images are read or copied, and no GPU is needed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-metadata", type=Path, default=None,
                        help="Optional train/val-only CSV with file_path, caption, split for the trainer")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    with args.metadata.open(newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"product_id", "image_path"} <= set(reader.fieldnames):
            raise ValueError("CSV must include product_id and image_path")
        fields = reader.fieldnames
        rows = list(reader)
    partitions = split_rows(rows, args.seed, args.validation_fraction, args.test_fraction)
    validate_no_product_overlap(partitions)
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
        json.dumps({"seed": args.seed, "partitions": summary}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
