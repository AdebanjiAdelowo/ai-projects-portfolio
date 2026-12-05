"""CPU-only regression tests for the restored image I/O module."""
import numpy as np
import pytest
from PIL import Image
from src.data.io import load_image, load_mask, save_mask, save_rgba, collect_pairs


def test_mask_roundtrip(tmp_path):
    mask = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    path = tmp_path / "mask.png"
    save_mask(mask, path)
    assert np.allclose(load_mask(path), mask, atol=1 / 255)


def test_rgba_roundtrip(tmp_path):
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    alpha = np.ones((2, 3), dtype=np.float32)
    path = tmp_path / "rgba.png"
    save_rgba(rgb, alpha, path)
    with Image.open(path) as img:
        assert img.mode == "RGBA"
        assert img.size == (3, 2)


def test_bad_dimensions(tmp_path):
    with pytest.raises(ValueError):
        save_rgba(np.zeros((2, 2, 3), dtype=np.uint8),
                  np.zeros((3, 2), dtype=np.float32), tmp_path / "bad.png")


def test_pair_collection(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (2, 2)).save(images / "a.jpg")
    Image.new("L", (2, 2)).save(masks / "a.png")
    pairs = collect_pairs(images, masks)
    assert len(pairs) == 1
    assert load_image(pairs[0][0]).shape == (2, 2, 3)
