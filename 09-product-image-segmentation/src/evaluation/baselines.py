"""Simple CPU-only segmentation baselines for held-out evaluation.

These are deliberately weak, reproducible reference methods; neither uses labels
from the test set. Output masks have shape HxW and values in [0, 1].
"""
import numpy as np


def full_foreground(image: np.ndarray) -> np.ndarray:
    """All pixels are foreground; useful as a trivial reference."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB image")
    return np.ones(image.shape[:2], dtype=np.float32)


def center_rectangle(image: np.ndarray, fraction: float = 0.7) -> np.ndarray:
    """Fixed centered rectangular mask; does not learn from evaluation labels."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB image")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    height, width = image.shape[:2]
    h = max(1, round(height * fraction))
    w = max(1, round(width * fraction))
    top, left = (height - h) // 2, (width - w) // 2
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top:top + h, left:left + w] = 1.0
    return mask
