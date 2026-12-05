"""BiRefNet wrapper — SOTA transformer-based background removal.

Model: BiRefNet (Zheng et al., 2024), MIT licence
HuggingFace: ZhengPeng7/BiRefNet ("general use" weights)
  pip install -e ".[model]"   (torch, transformers, timm, einops, kornia)

The weights are on HuggingFace, so no separate weight download is needed. The
repository ships its own model code (``trust_remote_code``), so the revision is
pinned: an unpinned load would run whatever code is on ``main`` that day.

Training data of these weights, per the upstream README: DIS5K-TR, DIS-TEs,
DUTS-TR/TE, HRSOD-TR/TE, UHRSD-TR/TE, HRS10K-TR/TE, P3M-10k (train and both
test sets) and TR-humans. Scores on any of those sets are not held-out results.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .base import BaseSegmentationModel

HF_REPO = "ZhengPeng7/BiRefNet"
# main as of 2026-02-04; model.safetensors SHA-256 9ab37426...8ce356a154.
HF_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def birefnet_preprocess(image: np.ndarray, size: tuple[int, int] = (1024, 1024)) -> np.ndarray:
    """Upstream recipe: stretch-resize (PIL bilinear), scale to [0, 1], ImageNet-normalize.

    Returns a 1x3xHxW float32 array. Not letterboxed: the model card resizes
    without preserving aspect ratio, and black padding is out of distribution.
    """
    height, width = size
    resized = Image.fromarray(image).resize((width, height), Image.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[np.newaxis])


def resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize of a float mask back to the input size, kept in [0, 1]."""
    out = Image.fromarray(mask.astype(np.float32), mode="F").resize((width, height), Image.BILINEAR)
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)


class BiRefNetModel(BaseSegmentationModel):
    """Wraps BiRefNet via HuggingFace transformers for zero-shot background removal."""

    INPUT_SIZE = (1024, 1024)

    def __init__(self, device: str = "cpu", revision: str = HF_REVISION):
        super().__init__(weights_path=None, device=device)
        self.revision = revision

    def load(self) -> None:
        from transformers import AutoModelForImageSegmentation

        # Set HF_HUB_OFFLINE=1 to load only from the local cache.
        self._model = AutoModelForImageSegmentation.from_pretrained(
            HF_REPO, revision=self.revision, trust_remote_code=True,
            dtype=torch.float32,
        )
        self._model.to(self.device).eval()

    def predict(self, image: np.ndarray) -> np.ndarray:
        if image.shape[2] == 4:
            image = image[:, :, :3]
        x = torch.from_numpy(birefnet_preprocess(image, self.INPUT_SIZE)).to(self.device)
        with torch.inference_mode():
            pred = self._model(x)[-1].sigmoid()
        pred = pred.squeeze().float().cpu().numpy()
        return resize_mask(pred, *image.shape[:2])
