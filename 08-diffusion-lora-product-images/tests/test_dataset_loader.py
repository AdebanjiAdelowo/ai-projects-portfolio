"""CPU tests for the training dataset: crop order, augmentation flags, SDXL crop metadata."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

for module in ("torch", "torchvision", "transformers"):
    pytest.importorskip(module)
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dataset_loader import ProductImageDataset, build_dataloaders  # noqa: E402


class StubTokenizer:
    model_max_length = 8

    def __call__(self, text, **_):
        class Out:
            input_ids = torch.zeros(1, 8, dtype=torch.long)
        return Out()


@pytest.fixture
def metadata(tmp_path):
    # 400x300 photo; the "product" fills the left and right thirds, as in the
    # 2026-10-20 probe that showed crop-before-resize kept no product pixels.
    canvas = np.full((300, 400, 3), 255, dtype=np.uint8)
    canvas[:, :133] = canvas[:, 267:] = (200, 30, 30)
    # An asymmetric mark so a horizontal flip is detectable.
    canvas[140:160, 100:120] = (0, 0, 255)
    path = tmp_path / "p.png"
    Image.fromarray(canvas).save(path)
    csv_path = tmp_path / "metadata.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_path", "caption", "split"])
        writer.writeheader()
        for split in ("train", "val"):
            writer.writerow({"file_path": str(path), "caption": "a photo of sks item", "split": split})
    return csv_path


def product_fraction(pixel_values):
    rgb = (pixel_values * 0.5 + 0.5) * 255
    red = (rgb[0] > 150) & (rgb[1] < 80) & (rgb[2] < 80)
    return red.float().mean().item()


def test_resize_then_crop_keeps_the_product(metadata):
    item = ProductImageDataset(str(metadata), StubTokenizer(), resolution=64, random_flip=False)[0]
    assert item["pixel_values"].shape == (3, 64, 64)
    assert product_fraction(item["pixel_values"]) > 0.5
    # Short side 300 -> 64, so width becomes 85 and the centre crop starts at x=10.
    assert item["original_size"].tolist() == [300, 400]
    assert item["crop_top_left"].tolist() == [0, 10]


def test_random_flip_follows_config(metadata):
    def flipped_in_any_epoch(random_flip):
        train_loader, _ = build_dataloaders(str(metadata), StubTokenizer(), resolution=64,
                                            num_workers=0, random_flip=random_flip)
        dataset = train_loader.dataset
        reference = ProductImageDataset(str(metadata), StubTokenizer(), resolution=64,
                                        random_flip=False)[0]["pixel_values"]
        seen = []
        for epoch in range(8):
            dataset.set_epoch(epoch)
            seen.append(not torch.equal(dataset[0]["pixel_values"], reference))
        return dataset.random_flip, any(seen)

    assert flipped_in_any_epoch(False) == (False, False)
    # With p=0.5 per epoch, 8 epochs without a flip would be a 1-in-256 seed accident;
    # the augmentation seed is fixed, so this outcome is deterministic.
    assert flipped_in_any_epoch(True) == (True, True)


def test_validation_never_flips(metadata):
    _, val_loader = build_dataloaders(str(metadata), StubTokenizer(), resolution=64, num_workers=0)
    assert val_loader is not None and val_loader.dataset.random_flip is False
