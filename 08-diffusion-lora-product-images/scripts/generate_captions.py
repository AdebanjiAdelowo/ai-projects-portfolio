"""
BLIP-2 captioning for diffusion LoRA training images.

Generates captions for each image, prepends a trigger word, and writes
a CSV metadata file ready for the training dataset loader.

Usage:
  python scripts/generate_captions.py \
      --image_dir   data/processed/ \
      --output      data/metadata.csv \
      --trigger_word "sks eyewear" \
      --batch_size  4

Requires a GPU. BLIP-2 (2.7B OPT) fits in ~14GB VRAM at fp16.
For <12GB VRAM, use --model Salesforce/blip-image-captioning-base instead.

--split is required:
  none   write captions without a split column; then assign product-disjoint
         splits with split_products.py (needs a product_id column you add).
  image  assign train/val per IMAGE at random. Views of one product then land in
         both splits, so validation loss and checkpoint choice see the products
         they were trained on. Only for quick exploration, never for held-out
         evaluation.
"""

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

# torch and transformers are imported where needed, so the --split guard runs
# before the captioning stack is loaded.

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate BLIP-2 captions for training images")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--output", required=True, help="Path to output CSV")
    parser.add_argument("--trigger_word", default="sks eyewear",
                        help="Trigger token prepended to every caption")
    parser.add_argument("--model", default="Salesforce/blip2-opt-2.7b",
                        help="BLIP-2 model ID from Hugging Face Hub")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--split", choices=("none", "image"), required=True,
                        help="none: no split column (use split_products.py); "
                             "image: per-image random split, exploration only")
    parser.add_argument("--val_fraction", type=float, default=0.1,
                        help="With --split image: fraction of images held out for validation")
    return parser.parse_args(argv)


def load_model(model_id: str, device: str):
    import torch
    from transformers import AutoProcessor, Blip2ForConditionalGeneration

    print(f"Loading {model_id} on {device}...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = Blip2ForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
    )
    model.eval()
    return processor, model


def caption_batch(images: list, processor, model, device: str, max_new_tokens: int) -> list[str]:
    import torch

    dtype = torch.float16 if device == "cuda" else torch.float32
    inputs = processor(images=images, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.batch_decode(ids, skip_special_tokens=True)


def assign_splits(paths: list, val_fraction: float) -> dict:
    import random
    random.seed(42)
    n_val = max(1, int(len(paths) * val_fraction))
    val_set = set(random.sample([str(p) for p in paths], n_val))
    return {str(p): "val" if str(p) in val_set else "train" for p in paths}


def main(argv=None):
    args = parse_args(argv)
    if args.split == "image":
        print("WARNING: --split image assigns train/val per image, not per product. Views of one "
              "product leak across splits; do not use this file for held-out evaluation.",
              file=sys.stderr)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CPU inference will be very slow. Use a GPU if possible.")

    image_dir = Path(args.image_dir)
    image_paths = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])
    print(f"Found {len(image_paths)} images in {image_dir}")

    splits = assign_splits(image_paths, args.val_fraction) if args.split == "image" else None
    processor, model = load_model(args.model, device)

    rows = []
    for i in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[i : i + args.batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]

        captions = caption_batch(images, processor, model, device, args.max_new_tokens)

        for path, auto_caption in zip(batch_paths, captions):
            auto_caption = auto_caption.strip()
            full_caption = f"a photo of {args.trigger_word} {auto_caption}"
            rows.append({
                "file_path": str(path),
                "caption": full_caption,
                "trigger_word": args.trigger_word,
                "auto_caption": auto_caption,
                **({"split": splits[str(path)]} if splits else {}),
            })
            print(f"  {path.name}: {full_caption[:80]}...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nMetadata written to {output_path}")
    if splits:
        n_train = sum(1 for r in rows if r["split"] == "train")
        print(f"  Train: {n_train}  |  Val: {len(rows) - n_train}  (per-image split: exploration only)")
    else:
        print("\nNEXT STEP: add product_id, then run split_products.py for product-disjoint splits")


if __name__ == "__main__":
    main()
