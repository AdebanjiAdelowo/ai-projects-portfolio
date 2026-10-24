"""Build a curated eyewear manifest from Amazon Berkeley Objects (ABO) listings (CPU).

ABO is CC BY 4.0; credit "Amazon.com" for the images
(https://amazon-berkeley-objects.s3.amazonaws.com/index.html).

Product identity for splitting is the *frame design*, not the listing: ABO lists
colour variants and the same product in several marketplaces as separate item_ids,
and 90 eyewear image ids appear under more than one listing. product_id is
therefore a frame-family key (see frame_family). An image listed under two frame
families is not a view of either: in ABO these are Obsidian's glasses-case photo,
which would otherwise chain 25 frame designs into one group. Such images are
excluded; any other image shared across groups merges them. Excluded listings and
images are written to the summary with their reason.

Captions are a template over metadata fields (no captioning model), so they are
reproducible but coarse; review them before training.

Inputs (under --abo-root): listings/listings/metadata/listings_*.json.gz from
abo-listings.tar and images.csv.gz from images/metadata/. --download fetches the
selected originals one by one (~150 KB each) into --image-dir.

Example:
  python scripts/build_abo_manifest.py --abo-root ~/datasets/diff08/abo \
      --image-dir ~/datasets/diff08/abo/eyewear_original --output data/abo_eyewear.csv --download
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import re
import socket
import urllib.request
from pathlib import Path

BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/images/original/"
EYEWEAR_TYPES = {"EYEWEAR", "SUNGLASSES"}
EYEWEAR_WORDS = ("sunglass", "glasses", "lunettes", "anteojos", "gafas", "eyewear")
SHAPES = (("aviator", ("aviator", "aviador")), ("cat-eye", ("cat-eye", "cat eye")),
          ("round", ("round", "ronda", "redond")), ("square", ("square", "cuadrad")),
          ("rimless", ("rimless", "browline")), ("oversized", ("oversized", "grande")))
FIELDS = ["product_id", "item_id", "image_id", "image_path", "caption", "source", "source_url",
          "license", "attribution", "brand", "model_number", "colour", "shape", "width", "height",
          "sha256"]


def value(listing, field, english=False):
    entries = listing.get(field) or []
    if english:
        entries = [e for e in entries if str(e.get("language_tag", "")).startswith("en")] or entries
    return entries[0].get("value") if entries else None


def frame_family(listing):
    """Group key for one frame design across colourways and marketplaces.

    Obsidian model numbers are "OB <frame> <colour code>", so the frame is OB NN.
    Générique numbers already name the frame. Naivo's variant naming is ambiguous
    (Holbrook appears in several lines), so all Naivo listings form one group: a
    coarser group can only remove leakage, never add it.
    """
    brand = value(listing, "brand") or "unknown"
    model = value(listing, "model_number")
    if brand == "Obsidian Sunglasses" and model and (m := re.match(r"OB (\d+)", model)):
        return f"obsidian-ob{m.group(1)}"
    if brand == "Naivo":
        return "naivo-all"
    if model:
        return f"{brand}-{model}".lower().replace(" ", "-")
    return f"{brand}-{value(listing, 'item_name')}".lower().replace(" ", "-")[:60]


def exclusion_reason(listing):
    name = (value(listing, "item_name") or "").lower()
    if not any(word in name for word in EYEWEAR_WORDS):
        return "title does not describe eyewear (product_type mislabelled)"
    if re.search(r"\btest\b", name) or "TEST" in str(value(listing, "model_number")):
        return "title marks it as a test listing"
    return None


def shape_of(listing):
    text = " ".join(filter(None, [value(listing, "item_name"), value(listing, "item_shape")])).lower()
    return next((shape for shape, words in SHAPES if any(w in text for w in words)), None)


def colour_of(listing):
    colour = value(listing, "color", english=True)
    if not colour:
        return None
    inner = re.search(r"\(([^)]*)\)", colour)  # "Noir (Matt Black/Smoke 001)" -> English part
    colour = inner.group(1) if inner else colour
    colour = re.sub(r"\b\d{3}\b", "", colour).strip(" /")
    return colour.lower() if colour.isascii() else None


def caption(trigger, shape, colour):
    words = ["a product photo of", trigger, "sunglasses"]
    details = " ".join(filter(None, [colour, shape]))
    return " ".join(words) + (f", {details} frame" if details else "") + ", white background"


def merge_shared_images(groups_by_item, images_by_item):
    """Union-find: listings sharing any image id end up in one group."""
    parent = {g: g for g in groups_by_item.values()}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    owner = {}
    for item, images in images_by_item.items():
        for image in images:
            if image in owner:
                a, b = find(groups_by_item[owner[image]]), find(groups_by_item[item])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[image] = item
    return {item: find(group) for item, group in groups_by_item.items()}


def load_listings(abo_root):
    listings = []
    for path in sorted(glob.glob(f"{abo_root}/listings/listings/metadata/listings_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            listings.extend(json.loads(line) for line in handle)
    if not listings:
        raise FileNotFoundError(f"No ABO listings under {abo_root}/listings/listings/metadata")
    return listings


def build(listings, image_meta, image_dir, trigger="sks"):
    selected, excluded = [], []
    for listing in listings:
        if not {p["value"] for p in listing.get("product_type", [])} & EYEWEAR_TYPES:
            continue
        reason = exclusion_reason(listing)
        if reason:
            excluded.append({"item_id": listing["item_id"], "reason": reason,
                             "item_name": value(listing, "item_name")})
        else:
            selected.append(listing)
    images_by_item = {l["item_id"]: [i for i in [l.get("main_image_id"), *l.get("other_image_id", [])] if i]
                      for l in selected}
    families = {l["item_id"]: frame_family(l) for l in selected}
    image_families = {}
    for item, images in images_by_item.items():
        for image in images:
            image_families.setdefault(image, set()).add(families[item])
    shared = {i for i, f in image_families.items() if len(f) > 1}
    excluded += [{"image_id": i, "reason": "image listed under several frame designs (packaging, not a view)",
                  "families": sorted(image_families[i])} for i in sorted(shared)]
    images_by_item = {item: [i for i in images if i not in shared] for item, images in images_by_item.items()}
    groups = merge_shared_images(families, images_by_item)
    rows, seen = [], set()
    for listing in selected:
        item = listing["item_id"]
        shape, colour = shape_of(listing), colour_of(listing)
        for image_id in images_by_item[item]:
            if image_id in seen:  # shared image: keep the first listing's copy only
                continue
            seen.add(image_id)
            meta = image_meta[image_id]
            rows.append({
                "product_id": groups[item], "item_id": item, "image_id": image_id,
                "image_path": str(Path(image_dir) / meta["path"]),
                "caption": caption(trigger, shape, colour), "source": "Amazon Berkeley Objects",
                "source_url": BASE_URL + meta["path"], "license": "CC-BY-4.0",
                "attribution": "Amazon.com (Amazon Berkeley Objects)",
                "brand": value(listing, "brand"), "model_number": value(listing, "model_number"),
                "colour": colour, "shape": shape, "width": meta["width"], "height": meta["height"],
                "sha256": "",
            })
    return rows, excluded


def download(rows, timeout=60):
    # Python's resolver tries IPv6 first; on this machine IPv6 stalls, so force IPv4.
    original = socket.getaddrinfo
    socket.getaddrinfo = lambda host, port, family=0, *a, **k: original(host, port, socket.AF_INET, *a, **k)
    try:
        for row in rows:
            path = Path(row["image_path"])
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(row["source_url"], timeout=timeout) as response:
                    data = response.read()
                path.with_suffix(".part").write_bytes(data)
                path.with_suffix(".part").rename(path)
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        socket.getaddrinfo = original


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--abo-root", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trigger", default="sks")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    with gzip.open(args.abo_root / "images.csv.gz", "rt", encoding="utf-8") as handle:
        image_meta = {r["image_id"]: r for r in csv.DictReader(handle)}
    rows, excluded = build(load_listings(args.abo_root), image_meta, args.image_dir, args.trigger)
    if args.download:
        download(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"images": len(rows), "products": len({r["product_id"] for r in rows}),
               "listings": len({r["item_id"] for r in rows}), "excluded": excluded,
               "downloaded": args.download}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "excluded"} |
                     {"excluded": len(excluded)}))


if __name__ == "__main__":
    main()
