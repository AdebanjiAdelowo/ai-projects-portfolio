"""Build a tiny, randomly initialised SDXL-shaped pipeline for CPU smoke tests.

It has the same component layout as stabilityai/stable-diffusion-xl-base-1.0
(two CLIP text encoders, a "text_time" conditioned UNet, a VAE, DDPM scheduler),
so scripts/train.py and scripts/infer.py run end to end on CPU in seconds. No
weights are downloaded; only CLIP tokenizer files (vocab.json, merges.txt) are
copied from --tokenizer-dir. Outputs are noise: this tests code paths only.

Also writes a few synthetic product images and a product-level metadata CSV
for scripts/split_products.py.

Example:
  python scripts/make_tiny_sdxl.py --tokenizer-dir <dir with vocab.json, merges.txt> \
      --output-dir /tmp/tiny_sdxl --data-dir /tmp/tiny_data
"""
import argparse
import csv
import json
import shutil
from pathlib import Path


def build(tokenizer_dir, output_dir):
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import (CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection,
                              CLIPTokenizer)

    torch.manual_seed(0)
    tokenizer = CLIPTokenizer(str(Path(tokenizer_dir) / "vocab.json"),
                              str(Path(tokenizer_dir) / "merges.txt"), model_max_length=77)
    vocab = len(tokenizer)

    def text_config(hidden, projection):
        return CLIPTextConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2,
                              num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77,
                              projection_dim=projection, bos_token_id=tokenizer.bos_token_id,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)

    text_encoder = CLIPTextModel(text_config(16, 16))
    text_encoder_2 = CLIPTextModelWithProjection(text_config(16, 16))
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32,
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 1),
        projection_class_embeddings_input_dim=16 + 6 * 8, norm_num_groups=8)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 16),
                        down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2, norm_num_groups=8, sample_size=32)
    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear",
                              beta_start=0.00085, beta_end=0.012)
    pipeline = StableDiffusionXLPipeline(vae=vae, text_encoder=text_encoder,
                                         text_encoder_2=text_encoder_2, tokenizer=tokenizer,
                                         tokenizer_2=tokenizer, unet=unet, scheduler=scheduler)
    pipeline.save_pretrained(output_dir)
    return output_dir


def write_images(data_dir, n_products=6, views=2):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    images = Path(data_dir) / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in range(n_products):
        colour = rng.integers(0, 255, 3)
        for v in range(views):
            # Non-square, larger than the training resolution, to exercise resize then crop.
            # Distinct products differ in layout as well as colour, as real catalogue
            # shots do; otherwise the near-duplicate check rightly flags them.
            canvas = np.full((48 + 8 * v, 40 + 4 * p, 3), 255, dtype=np.uint8)
            top, left, size = 4 + 5 * (p % 3), 2 + 6 * (p // 2), 14 + 4 * (p % 4)
            canvas[top:top + size, left:left + size + 6 * (p % 2)] = colour
            canvas[top + size:, :left + 4] = colour // 2
            path = images / f"product{p}_view{v}.png"
            Image.fromarray(canvas).save(path)
            rows.append({"product_id": f"P{p}", "image_path": str(path),
                         "caption": f"a product photo of sks item {p}, view {v}, white background"})
    metadata = Path(data_dir) / "curated_products.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["product_id", "image_path", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    build(args.tokenizer_dir, args.output_dir)
    metadata = write_images(args.data_dir)
    print(json.dumps({"model_dir": str(args.output_dir), "metadata": str(metadata)}))


if __name__ == "__main__":
    main()
