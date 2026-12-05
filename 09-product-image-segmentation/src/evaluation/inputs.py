"""Verified evaluation inputs: the exported manifest and the files it pins.

``prepare_finegrain.py`` writes manifest version 2, which records the SHA-256 of
every file as written to disk (masks are re-encoded as binary PNGs, so their
hash differs from the source mask bytes). ``verify_inputs`` checks each file
an evaluation will score against those hashes and returns the verified bytes,
so what is scored is exactly what was hashed.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

REPO = "finegrain/finegrain-product-masks-lite"
REVISION = "17c618f809f87091e35533e0c4dacda065448d7d"
PARQUET_SHA256 = "09523852fe7b22f2f4c356ee209cd5384e18ecefdf512658e95ae1b0c7c42ad3"
MANIFEST_VERSION = 2


class InputVerificationError(ValueError):
    """An evaluation input is missing, altered or not the pinned dataset."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_mask_png(binary: np.ndarray) -> bytes:
    """The exact bytes the exporter writes for a binary mask."""
    buf = io.BytesIO()
    Image.fromarray(binary.astype(np.uint8) * 255).save(buf, format="PNG")
    return buf.getvalue()


@dataclass(frozen=True)
class VerifiedFiles:
    manifest: dict
    manifest_sha256: str
    files: dict[str, bytes]  # manifest-relative path -> verified bytes

    def image(self, record: dict) -> np.ndarray:
        with Image.open(io.BytesIO(self.files[record["image_file"]])) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()

    def mask(self, record: dict) -> np.ndarray:
        with Image.open(io.BytesIO(self.files[record["mask_file"]])) as image:
            return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def _relative_file(data_dir: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 2 \
            or rel.parts[0] not in ("images", "masks"):
        raise InputVerificationError(f"manifest file path not allowed: {name!r}")
    return data_dir / rel


def load_manifest(data_dir: Path) -> tuple[dict, str]:
    raw = (data_dir / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise InputVerificationError(
            f"manifest version {manifest.get('manifest_version')!r}; version "
            f"{MANIFEST_VERSION} (exported-file hashes) is required: rerun prepare_finegrain.py")
    pinned = {"dataset": REPO, "revision": REVISION, "parquet_sha256": PARQUET_SHA256}
    for key, value in pinned.items():
        if manifest.get(key) != value:
            raise InputVerificationError(f"manifest {key} {manifest.get(key)!r} != pinned {value!r}")
    return manifest, sha256(raw)


def verify_inputs(data_dir: Path, records: list[dict], manifest: dict,
                  manifest_sha256: str) -> VerifiedFiles:
    """Hash every image and mask the given records use; raise on any mismatch."""
    files: dict[str, bytes] = {}
    for record in records:
        for key in ("image_file", "mask_file"):
            name = record[key]
            path = _relative_file(data_dir, name)
            if path.is_symlink() or not path.is_file():
                raise InputVerificationError(f"{name}: missing or not a regular file")
            data = path.read_bytes()
            if sha256(data) != record[f"{key}_sha256"]:
                raise InputVerificationError(f"{name}: SHA-256 does not match the manifest")
            files[name] = data
        with Image.open(io.BytesIO(files[record["mask_file"]])) as mask:
            if mask.size != (record["width"], record["height"]):
                raise InputVerificationError(f"{record['mask_file']}: size != manifest")
    return VerifiedFiles(manifest, manifest_sha256, files)
