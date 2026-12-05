"""Exact and perceptual image fingerprints for leakage and memorization checks (CPU, Pillow only).

dHash (difference hash) compares adjacent pixels of a 9x8 greyscale thumbnail,
giving a 64-bit fingerprint that survives resizing and re-encoding. A Hamming
distance of 0-5 bits usually means the same picture; it does not catch crops,
large edits or different photos of the same product. Because it ignores colour,
two products with the same layout (common for catalogue shots on white) can
collide, so near-duplicates also require a similar 4x4 colour layout.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dhash(path_or_image, size=8):
    image = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    with image.convert("L") as grey:
        pixels = np.asarray(grey.resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = 0
    for flag in (pixels[:, :-1] > pixels[:, 1:]).ravel():
        bits = (bits << 1) | int(flag)
    return bits


def colour_grid(path_or_image, cells=4):
    """Mean RGB of each cell of a cells x cells grid (3 * cells**2 values, 0-255)."""
    image = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    with image.convert("RGB") as rgb:
        return tuple(int(v) for v in np.asarray(rgb.resize((cells, cells), Image.Resampling.BOX)).ravel())


def colour_distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def fingerprint(path):
    return {"sha256": sha256_file(path), "dhash": dhash(path), "colour": colour_grid(path)}


def is_near_duplicate(a, b, dhash_threshold=4, colour_threshold=12.0):
    return (a["sha256"] == b["sha256"] or
            (hamming(a["dhash"], b["dhash"]) <= dhash_threshold and
             colour_distance(a["colour"], b["colour"]) <= colour_threshold))


def hamming(a, b):
    return bin(a ^ b).count("1")


def near_duplicate_pairs(items, dhash_threshold=4, colour_threshold=12.0):
    """items: list of (key, fingerprint). Returns [(key_a, key_b, dhash_distance)]."""
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if is_near_duplicate(a, b, dhash_threshold, colour_threshold):
                pairs.append((items[i][0], items[j][0], hamming(a["dhash"], b["dhash"])))
    return pairs
