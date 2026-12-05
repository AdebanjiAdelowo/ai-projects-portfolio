"""BiRefNet wrapper pre/postprocessing with a stand-in network (no weights).

Skipped where torch is not installed (the lightweight API CI environment).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.birefnet import (  # noqa: E402
    HF_REVISION,
    IMAGENET_MEAN,
    IMAGENET_STD,
    BiRefNetModel,
    birefnet_preprocess,
)


def test_preprocess_stretches_and_normalizes():
    image = np.full((30, 90, 3), 255, dtype=np.uint8)
    x = birefnet_preprocess(image, (64, 64))
    assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
    # Stretched, not letterboxed: no padding rows at the normalized value of black.
    np.testing.assert_allclose(x[0, :, 0, 0], (1 - IMAGENET_MEAN) / IMAGENET_STD, rtol=1e-5)


class _BrightnessNet(torch.nn.Module):
    """Logits from the red channel, so foreground is where the input is red."""

    def forward(self, x):
        return [x[:, :1] * 10]


def test_predict_returns_aligned_mask_at_input_size():
    model = BiRefNetModel()
    model._model = _BrightnessNet()
    model.INPUT_SIZE = (64, 64)
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    image[:, 60:, 0] = 255  # right part red
    mask = model.predict(image)
    assert mask.shape == (40, 100) and mask.dtype == np.float32
    assert 0 <= mask.min() and mask.max() <= 1
    assert mask[:, 70:].min() > 0.99 and mask[:, :50].max() < 0.01


def test_revision_is_pinned():
    assert len(HF_REVISION) == 40 and BiRefNetModel().revision == HF_REVISION
