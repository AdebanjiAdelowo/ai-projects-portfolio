"""Build a manifest for subjects of the DreamBooth dataset (google/dreambooth, CPU).

Each subject is one physical object photographed 4-6 times, so product_id is the
subject name. Licences come from the dataset's references_and_licenses.txt:
"Photos taken by <author>" subjects are the authors' own photos, distributed under
the repository's CC BY 4.0 licence; "(credit: unsplash.com/@user)" subjects are
under the Unsplash License. Subjects with any other provenance are rejected.

Captions follow the DreamBooth convention "a photo of <trigger> <class>", with the
class from prompts_and_classes.txt.

Example:
  python scripts/build_dreambooth_manifest.py --dataset-dir ~/datasets/diff08/dreambooth/src/dreambooth-main/dataset \
      --subjects shiny_sneaker fancy_boot colorful_sneaker candle pink_sunglasses --output data/dreambooth.csv
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from PIL import Image

FIELDS = ["product_id", "image_path", "caption", "class_noun", "source", "source_url", "license",
          "attribution", "width", "height", "sha256"]
REPO = "https://github.com/google/dreambooth"


def parse_licences(text):
    """subject -> {"license", "attribution", "urls": {index: url}} from references_and_licenses.txt."""
    entries, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        # Subject names start with a letter; "00: https://..." lines are image URLs.
        if m := re.match(r"^([a-z][a-z0-9_]*):\s*(.*)$", line):
            subject, rest = m.groups()
            if rest.startswith("Photos taken by"):
                entries[subject] = {"license": "CC-BY-4.0", "urls": {},
                                    "attribution": f"{rest.removeprefix('Photos taken by').strip()} "
                                                   f"(DreamBooth dataset, {REPO})"}
                current = None
            elif rest == "":
                current = subject
                entries[subject] = {"license": None, "attribution": None, "urls": {}}
            else:
                # e.g. red_cartoon: commissioned art; not covered by the two vetted licences.
                entries[subject] = {"license": None, "attribution": rest, "urls": {}}
                current = None
        elif current and (m := re.match(r"^\(credit:\s*(https://unsplash\.com/@\S+)\)$", line)):
            entries[current].update(license="Unsplash", attribution=f"{m.group(1)} on Unsplash")
        elif current and (m := re.match(r"^(\d\d):\s*(https://unsplash\.com/photos/\S+)", line)):
            entries[current]["urls"][m.group(1)] = m.group(2)
    return entries


def parse_classes(text):
    classes = {}
    for line in text.splitlines():
        if m := re.match(r"^([a-z0-9_]+),(.+)$", line.strip()):
            if m.group(1) != "subject_name":
                classes[m.group(1)] = m.group(2).strip()
    return classes


def build(dataset_dir, subjects, trigger="sks"):
    dataset_dir = Path(dataset_dir)
    licences = parse_licences((dataset_dir / "references_and_licenses.txt").read_text(encoding="utf-8"))
    classes = parse_classes((dataset_dir / "prompts_and_classes.txt").read_text(encoding="utf-8"))
    rows = []
    for subject in subjects:
        entry = licences.get(subject)
        if not entry or entry["license"] is None:
            raise ValueError(f"{subject}: no vetted licence in references_and_licenses.txt")
        for path in sorted((dataset_dir / subject).glob("*.jpg")):
            if entry["license"] == "Unsplash" and path.stem not in entry["urls"]:
                raise ValueError(f"{path}: no Unsplash source URL listed")
            with Image.open(path) as image:
                width, height = image.size
            rows.append({
                "product_id": subject, "image_path": str(path),
                "caption": f"a photo of {trigger} {classes[subject]}", "class_noun": classes[subject],
                "source": "DreamBooth dataset", "source_url": entry["urls"].get(path.stem, REPO),
                "license": entry["license"], "attribution": entry["attribution"],
                "width": width, "height": height,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--trigger", default="sks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build(args.dataset_dir, args.subjects, args.trigger)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"images": len(rows), "subjects": sorted({r["product_id"] for r in rows}),
                      "licenses": sorted({r["license"] for r in rows})}))


if __name__ == "__main__":
    main()
