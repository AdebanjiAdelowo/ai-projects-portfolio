"""Image I/O utilities shared by inference, evaluation and API."""
from pathlib import Path
import numpy as np
from PIL import Image


def load_image(path, mode="RGB"):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode), dtype=np.uint8).copy()


def load_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def _save(array, path, mode):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode=mode).save(target, format="PNG")
    return target


def save_mask(mask, path):
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Mask must have shape (height, width)")
    return _save(np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8), path, "L")


def save_rgba(image, mask, path):
    rgb = np.asarray(image, dtype=np.uint8)
    alpha = np.asarray(mask, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != alpha.shape:
        raise ValueError("RGB image and mask dimensions must agree")
    rgba = np.dstack([rgb, np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    return _save(rgba, path, "RGBA")


def collect_pairs(image_dir, mask_dir):
    """Return sorted (image_path, mask_path) pairs, rejecting unmatched images."""
    images = sorted(p for p in Path(image_dir).iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    masks = {p.stem: p for p in Path(mask_dir).iterdir() if p.suffix.lower() == ".png"}
    missing = [p.name for p in images if p.stem not in masks]
    if missing:
        raise ValueError(f"Missing masks for: {missing}")
    return [(p, masks[p.stem]) for p in images]
