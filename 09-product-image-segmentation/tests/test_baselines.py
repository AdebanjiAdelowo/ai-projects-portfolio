import numpy as np
import pytest

from src.evaluation.baselines import center_rectangle, full_foreground


def test_full_foreground():
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    mask = full_foreground(image)
    assert mask.shape == (8, 10)
    assert np.all(mask == 1)


def test_center_rectangle():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = center_rectangle(image, fraction=0.6)
    assert mask.sum() == 36
    assert mask[5, 5] == 1
    assert mask[0, 0] == 0


def test_invalid_fraction():
    with pytest.raises(ValueError):
        center_rectangle(np.zeros((3, 3, 3), dtype=np.uint8), 0)
