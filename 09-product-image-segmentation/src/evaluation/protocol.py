"""Held-out evaluation protocol: box conditioning, grouping and grouped bootstrap.

See EVALUATION_PROTOCOL.md for the frozen choices and why they were made.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .metrics import dice_score, iou_score, mad_score, precision_recall

Predictor = Callable[[np.ndarray], np.ndarray]


def dhash(gray: np.ndarray, size: int = 16) -> np.ndarray:
    """256-bit difference hash of a grayscale image, for near-duplicate grouping."""
    from PIL import Image

    small = np.asarray(Image.fromarray(gray).resize((size + 1, size), Image.BILINEAR), dtype=float)
    return (small[:, 1:] > small[:, :-1]).ravel()


def cluster_ids(exact_keys: Sequence[str], hashes: Sequence[np.ndarray], max_bits: int) -> list[int]:
    """Union rows with the same image, or images within ``max_bits`` dHash bits.

    Returns a cluster id per row, numbered by first appearance.
    """
    parent = list(range(len(exact_keys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(exact_keys)):
        for j in range(i):
            if exact_keys[i] == exact_keys[j] or int((hashes[i] != hashes[j]).sum()) <= max_bits:
                parent[find(i)] = find(j)
    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(exact_keys))]


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Tight (x0, y0, x1, y1) box of a binary mask, x1/y1 exclusive."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask has no bounding box")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_box(box: Sequence[int], width: int, height: int, margin: float = 0.05) -> tuple[int, int, int, int]:
    """Grow a box by ``margin`` of its own width/height on every side, clipped to the image."""
    x0, y0, x1, y1 = box
    dx, dy = round((x1 - x0) * margin), round((y1 - y0) * margin)
    return max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)


def predict_in_box(predict: Predictor, image: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """Run ``predict`` on the crop and paste it into an all-background full-size mask."""
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    pred = np.asarray(predict(crop), dtype=np.float32)
    if pred.shape != crop.shape[:2]:
        raise ValueError(f"prediction {pred.shape} != crop {crop.shape[:2]}")
    full = np.zeros(image.shape[:2], dtype=np.float32)
    full[y0:y1, x0:x1] = pred
    return full


def boundary_tolerance(height: int, width: int, fraction: float = 0.0075) -> float:
    """Boundary match tolerance in pixels: a fraction of the image diagonal (Csurka et al. 2013)."""
    return max(1.0, fraction * float(np.hypot(height, width)))


def _boundary(mask: np.ndarray) -> np.ndarray:
    # Inner boundary; the image border is not an object edge.
    return mask & ~binary_erosion(mask, border_value=1)


def boundary_f1_edt(pred: np.ndarray, gt: np.ndarray, tolerance: float) -> float:
    """Boundary F1 with Euclidean tolerance. Both boundaries empty scores 1."""
    bp, bg = _boundary(pred), _boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    near_gt = distance_transform_edt(~bg) <= tolerance
    near_pred = distance_transform_edt(~bp) <= tolerance
    precision = (bp & near_gt).sum() / bp.sum()
    recall = (bg & near_pred).sum() / bg.sum()
    return float(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))


def score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Per-row metrics. ``pred`` is soft [0, 1]; ``gt`` is binary {0, 1}."""
    if pred.shape != gt.shape:
        raise ValueError(f"prediction {pred.shape} != ground truth {gt.shape}")
    p, g = pred >= threshold, gt >= 0.5
    precision, recall = precision_recall(pred, gt, threshold)
    return {
        "iou": iou_score(pred, gt, threshold),
        "dice": dice_score(pred, gt, threshold),
        "precision": precision,
        "recall": recall,
        "boundary_f1": boundary_f1_edt(p, g, boundary_tolerance(*gt.shape)),
        "mae": mad_score(pred, gt),
    }


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[int], n_boot: int = 2000,
                      seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """Row mean with a percentile CI from resampling whole clusters.

    Rows that share an image (or a near-duplicate one) are not independent, so
    clusters, not rows, are the resampling unit. For a paired comparison pass
    per-row differences.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    sums = np.array([values[clusters == c].sum() for c in ids])
    counts = np.array([(clusters == c).sum() for c in ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    alpha = (1 - level) / 2
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(boot, alpha)),
        "ci_high": float(np.quantile(boot, 1 - alpha)),
        "n_rows": int(len(values)),
        "n_clusters": int(len(ids)),
    }
