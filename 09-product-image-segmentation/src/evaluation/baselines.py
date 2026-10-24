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


def grabcut(image: np.ndarray, inset: float = 0.05 / 1.1, iterations: int = 5,
            max_side: int = 512, seed: int = 0) -> np.ndarray:
    """OpenCV GrabCut initialised with a rectangle inset from the image edges.

    Meant for box-conditioned crops: the default inset undoes the 5% margin the
    protocol adds around the target box, so the rectangle is the box itself.
    Runs at ``max_side`` pixels for speed and is seeded, so it is deterministic.
    """
    import cv2

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB image")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else image
    sh, sw = small.shape[:2]
    dx, dy = round(sw * inset), round(sh * inset)
    rect = (dx, dy, max(1, sw - 2 * dx), max(1, sh - 2 * dy))
    if sw < 3 or sh < 3 or rect[2] >= sw - 1 and rect[3] >= sh - 1:
        # GrabCut needs some pixels outside the rectangle to model the background.
        return np.ones((height, width), dtype=np.float32)
    cv2.setRNGSeed(seed)
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(np.ascontiguousarray(small[:, :, ::-1]), mask, rect, bgd, fgd, iterations,
                cv2.GC_INIT_WITH_RECT)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    if scale < 1:
        fg = cv2.resize(fg, (width, height), interpolation=cv2.INTER_LINEAR)
    return fg
