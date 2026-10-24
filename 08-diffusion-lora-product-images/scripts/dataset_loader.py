"""
PyTorch Dataset for diffusion LoRA fine-tuning.

Reads image paths and captions from the metadata CSV produced by
generate_captions.py and returns pixel tensors + tokenized text.

Used by train.py — import ProductImageDataset from here.
"""

import csv
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import CLIPTokenizer


class ProductImageDataset(Dataset):
    """
    Args:
        metadata_csv:   Path to CSV with columns [file_path, caption, split]
        tokenizer:      Primary CLIP tokenizer (CLIP-L for SDXL, or only tokenizer for SD 1.5)
        tokenizer_2:    Secondary tokenizer (OpenCLIP-G for SDXL). None for SD 1.5.
        resolution:     Target image size (square)
        split:          "train" or "val" — filters the CSV
        center_crop:    Apply center crop before resize
        random_flip:    Apply random horizontal flip (train only)
    """

    def __init__(
        self,
        metadata_csv: str,
        tokenizer: CLIPTokenizer,
        tokenizer_2: Optional[CLIPTokenizer] = None,
        resolution: int = 1024,
        split: str = "train",
        center_crop: bool = True,
        random_flip: bool = True,
        seed: int = 0,
    ):
        self.tokenizer = tokenizer
        self.seed = seed
        self.epoch = 0
        self.tokenizer_2 = tokenizer_2
        self.resolution = resolution

        self.rows = []
        with open(metadata_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.rows.append(row)

        if not self.rows:
            raise ValueError(f"No rows found for split='{split}' in {metadata_csv}")

        self.center_crop = center_crop
        self.random_flip = random_flip and split == "train"
        # Resize the short side first, then crop. Cropping first (the previous
        # order) cut a resolution-sized patch out of the full-size photo, which
        # on large product shots often contained no product at all.
        self.resize = transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS)
        self.to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    def _tokenize(self, tokenizer: CLIPTokenizer, caption: str) -> torch.Tensor:
        tokens = tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        )
        return tokens.input_ids.squeeze(0)

    def set_epoch(self, epoch: int) -> None:
        """Augmentation is a function of (seed, epoch, index), independent of workers."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]

        with Image.open(row["file_path"]) as source:
            img = source.convert("RGB")
        original_size = (img.height, img.width)
        img = self.resize(img)
        generator = torch.Generator().manual_seed((self.seed * 1_000_003 + self.epoch) * 1_000_003 + idx)
        # As in diffusers' SDXL trainer: flip before cropping, so the recorded crop
        # offset describes the image the model actually sees.
        if self.random_flip and torch.rand(1, generator=generator).item() < 0.5:
            img = transforms.functional.hflip(img)
        if self.center_crop:
            top = max(0, round((img.height - self.resolution) / 2))
            left = max(0, round((img.width - self.resolution) / 2))
        else:
            top = int(torch.randint(0, img.height - self.resolution + 1, (1,), generator=generator))
            left = int(torch.randint(0, img.width - self.resolution + 1, (1,), generator=generator))
        img = transforms.functional.crop(img, top, left, self.resolution, self.resolution)
        pixel_values = self.to_tensor(img)

        caption = row["caption"]
        item = {
            "pixel_values": pixel_values,
            "input_ids": self._tokenize(self.tokenizer, caption),
            "caption": caption,
            "file_path": row["file_path"],
            # SDXL micro-conditioning: (orig_h, orig_w) and (crop_top, crop_left).
            "original_size": torch.tensor(original_size),
            "crop_top_left": torch.tensor((top, left)),
        }

        if self.tokenizer_2 is not None:
            item["input_ids_2"] = self._tokenize(self.tokenizer_2, caption)

        return item


def build_dataloaders(
    metadata_csv: str,
    tokenizer: CLIPTokenizer,
    tokenizer_2: Optional[CLIPTokenizer] = None,
    resolution: int = 1024,
    train_batch_size: int = 1,
    val_batch_size: int = 1,
    num_workers: int = 2,
    seed: int = 0,
    center_crop: bool = True,
    random_flip: bool = True,
) -> tuple:
    """Returns (train_loader, val_loader). val_loader is None if no val split exists.

    center_crop and random_flip come from the config's dataset section; they were
    previously hard-coded to True, so random_flip: false (needed when logos or text
    must not be mirrored) had no effect.
    """
    train_ds = ProductImageDataset(
        metadata_csv, tokenizer, tokenizer_2, resolution,
        split="train", center_crop=center_crop, random_flip=random_flip, seed=seed,
    )
    # A dedicated generator keeps iterator creation from consuming the global RNG,
    # which would otherwise shift noise sampling after a resume.
    train_loader = DataLoader(
        train_ds, batch_size=train_batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )

    try:
        val_ds = ProductImageDataset(
            metadata_csv, tokenizer, tokenizer_2, resolution,
            split="val", center_crop=center_crop, random_flip=False, seed=seed,
        )
        val_loader = DataLoader(
            val_ds, batch_size=val_batch_size,
            shuffle=False, num_workers=num_workers,
        )
    except ValueError:
        val_loader = None

    return train_loader, val_loader
