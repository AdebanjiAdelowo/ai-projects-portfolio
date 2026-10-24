#!/usr/bin/env python3
"""Export the pinned Finegrain Product Masks Lite test set to images, masks and a manifest.

Dataset: finegrain/finegrain-product-masks-lite (MIT), 120 (image, mask) rows,
103 distinct images. Each mask is ONE chosen object (a product, sometimes the
hanger it hangs on), not all foreground; see EVALUATION_PROTOCOL.md.

    python scripts/prepare_finegrain.py --out data/finegrain_lite

Writes <out>/images/fg_###.<ext> (original bytes), <out>/masks/fg_###.png and
<out>/manifest.json with hashes, sizes, the target box and the cluster id used
for grouped resampling. The parquet is fetched once into the shared Hugging
Face cache; set HF_HUB_OFFLINE=1 to use only that copy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.protocol import cluster_ids, dhash, mask_bbox  # noqa: E402

REPO = "finegrain/finegrain-product-masks-lite"
REVISION = "17c618f809f87091e35533e0c4dacda065448d7d"
FILENAME = "data/test-00000-of-00001.parquet"
PARQUET_SHA256 = "09523852fe7b22f2f4c356ee209cd5384e18ecefdf512658e95ae1b0c7c42ad3"
# Distinct images whose 256-bit dHash differs in at most this many bits are one
# cluster. Chosen by inspection before any model ran: rows 96/97 (same shelf,
# shifted, 15 bits) merge; the next-closest pair (30 bits) is different products.
NEAR_DUPLICATE_BITS = 20
EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def fetch_parquet() -> Path:
    if os.environ.get("SEGMENTATION_FORCE_IPV4") == "1":
        # Some networks have broken IPv6 that Python clients do not fall back from.
        resolve = socket.getaddrinfo
        socket.getaddrinfo = lambda host, port, family=0, *a, **k: resolve(
            host, port, socket.AF_INET, *a, **k)
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PARQUET_SHA256:
        raise RuntimeError(f"{path} SHA-256 {digest} != pinned {PARQUET_SHA256}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/finegrain_lite"))
    args = parser.parse_args()

    import pyarrow.parquet as pq

    rows = pq.read_table(fetch_parquet()).to_pylist()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)

    records, image_hashes, hashes = [], [], []
    for index, row in enumerate(rows):
        image_bytes, mask_bytes = row["image"]["bytes"], row["mask"]["bytes"]
        with Image.open(io.BytesIO(image_bytes)) as image:
            fmt, size, mode = image.format, image.size, image.mode
            orientation = image.getexif().get(0x0112, 1)
            image_hash = dhash(np.asarray(image.convert("L")))
        with Image.open(io.BytesIO(mask_bytes)) as mask_image:
            mask = np.asarray(mask_image.convert("L"))
        if mask.shape != (size[1], size[0]):
            raise ValueError(f"row {index}: mask {mask.shape[::-1]} != image {size}")
        if orientation != 1:
            raise ValueError(f"row {index}: EXIF orientation {orientation} needs handling")
        binary = mask >= 128
        stem = f"fg_{index:03d}"
        (args.out / "images" / f"{stem}{EXTENSIONS[fmt]}").write_bytes(image_bytes)
        Image.fromarray(binary.astype(np.uint8) * 255).save(args.out / "masks" / f"{stem}.png")
        image_hashes.append(hashlib.sha256(image_bytes).hexdigest())
        hashes.append(image_hash)
        records.append({
            "stem": stem,
            "row": index,
            "image_sha256": image_hashes[-1],
            "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
            "format": fmt,
            "mode": mode,
            "width": size[0],
            "height": size[1],
            "mask_fraction": round(float(binary.mean()), 6),
            "mask_soft_fraction": round(float(((mask > 0) & (mask < 255)).mean()), 6),
            "bbox_xyxy": list(mask_bbox(binary)),
        })

    clusters = cluster_ids(image_hashes, hashes, NEAR_DUPLICATE_BITS)
    for record, cluster in zip(records, clusters):
        record["cluster"] = cluster
        record["image_group"] = image_hashes.index(record["image_sha256"])

    manifest = {
        "dataset": REPO,
        "revision": REVISION,
        "file": FILENAME,
        "parquet_sha256": PARQUET_SHA256,
        "license": "MIT (dataset card)",
        "near_duplicate_bits": NEAR_DUPLICATE_BITS,
        "rows": len(records),
        "distinct_images": len(set(image_hashes)),
        "clusters": len(set(clusters)),
        "records": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(records)} rows, {manifest['distinct_images']} images, "
          f"{manifest['clusters']} clusters -> {args.out}")


if __name__ == "__main__":
    main()
