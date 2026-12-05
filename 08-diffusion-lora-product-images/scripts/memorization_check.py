"""Flag generated images that are near-copies of training images (CPU, Pillow only).

For each generated image, report the nearest training image by dHash Hamming
distance. Distances <= --threshold (default 5 of 64 bits) are flagged as likely
memorization. This is a cheap screen for verbatim copies; it does not detect
semantic memorization (e.g. reproducing a logo in a new pose), which needs an
embedding-based comparison and human review.

Example:
  python scripts/memorization_check.py --generated results/infer --training-csv data/splits/train.csv \
      --output results/memorization.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_hash import colour_distance, colour_grid, dhash, hamming  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def check(generated_paths, training_paths, threshold=5, colour_threshold=12.0):
    if not training_paths:
        raise ValueError("No training images")
    training = [(str(p), dhash(p), colour_grid(p)) for p in training_paths]
    rows = []
    for path in generated_paths:
        h, colour = dhash(path), colour_grid(path)
        nearest, distance, colour_gap = min(
            ((t, hamming(h, th), colour_distance(colour, tc)) for t, th, tc in training),
            key=lambda x: (x[1], x[2]))
        rows.append({"generated": str(path), "nearest_training": nearest, "dhash_distance": distance,
                     "colour_distance": round(colour_gap, 2),
                     "flagged": distance <= threshold and colour_gap <= colour_threshold})
    flagged = sum(r["flagged"] for r in rows)
    return {"status": "measured", "generated": len(rows), "training": len(training),
            "threshold": threshold, "colour_threshold": colour_threshold, "flagged": flagged,
            "flagged_fraction": flagged / len(rows) if rows else None, "per_image": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generated", type=Path, required=True, help="Directory of generated images")
    parser.add_argument("--training-csv", type=Path, required=True,
                        help="CSV with an image_path or file_path column (training images only)")
    parser.add_argument("--threshold", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.training_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        column = next((c for c in ("image_path", "file_path") if c in (reader.fieldnames or [])), None)
        if column is None:
            parser.error("Training CSV needs an image_path or file_path column")
        rows = [r for r in reader if r.get("split", "train") in ("train", "")]
    generated = sorted(p for p in args.generated.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    report = check(generated, [r[column] for r in rows], args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("generated", "training", "flagged", "flagged_fraction")}))


if __name__ == "__main__":
    main()
