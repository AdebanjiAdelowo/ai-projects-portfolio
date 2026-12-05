"""
Inference script: compare base model vs. LoRA fine-tuned model.

Generates a side-by-side grid for a set of test prompts and saves it to disk.

Usage:
  python scripts/infer.py \
      --base_model stabilityai/stable-diffusion-xl-base-1.0 \
      --lora_weights outputs/lora_weights/ \
      --prompts_file configs/eval_prompts.txt \
      --run_dir results/runs/2026-10-25_pink_sunglasses_r16 \
      --num_images 4

outputs/lora_weights/ should be the directory produced by train.py.

Evidence protection: --run_dir must not exist. It is created before any model is
loaded, and every file (grid.png, base_*.png, lora_*.png, pairs.json) is written
in exclusive-create mode, so an earlier run can never be overwritten; a rejected
run leaves the existing directory untouched. Use a new directory per run.

Pairing: image k of every prompt uses seed (--seed + k) for both models, so base
and LoRA image pairs share the initial noise. --base_prompts_file optionally gives
the base model its own prompt per line (e.g. the class noun instead of the
trigger token); by default both models get the identical prompt. pairs.json next
to the grid records every pair with its prompts, seed and generation settings.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image

# torch and diffusers are imported where needed, so argument and output-directory
# checks run (and are tested) without the generation stack.


DEFAULT_PROMPTS = [
    "a product photo of sks eyewear on white background, studio lighting, sharp focus",
    "a product photo of sks eyewear, side profile, minimal background",
    "sks eyewear displayed on a clean surface, editorial photography",
    "close-up of sks eyewear temple detail, macro photography",
]

NEGATIVE_PROMPT = "blurry, low quality, distorted, cartoon, painting, illustration, bokeh, grainy"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate base vs. LoRA comparison grid")
    parser.add_argument("--base_revision", default=None, help="Full pinned HF commit for both model loads")
    parser.add_argument("--weight_variant", choices=("auto", "fp16", "default"), default="auto",
                        help="Explicit fp16/default never falls back to another weight variant")
    parser.add_argument("--local-files-only", action="store_true", help="Never download model files")
    parser.add_argument("--resolution", type=int, default=None, help="Optional square output size, multiple of 8")
    parser.add_argument("--base_model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--lora_weights", required=True, help="Directory with saved LoRA weights")
    parser.add_argument("--prompts_file", default=None, help="Text file with one prompt per line")
    parser.add_argument("--base_prompts_file", default=None,
                        help="Optional base-model prompt per line, aligned with --prompts_file")
    parser.add_argument("--weight_name", default="pytorch_lora_weights.safetensors",
                        help="Diffusers-format LoRA file inside --lora_weights (written by train.py)")
    parser.add_argument("--run_dir", required=True, type=Path,
                        help="New directory for this run's grid, images and pairs.json; must not exist")
    parser.add_argument("--num_images", type=int, default=4, help="Images per prompt per model")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Default: cuda if available, else cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default=None,
                        help="Default: float16 on CUDA, float32 otherwise")
    return parser.parse_args(argv)


def load_prompts(prompts_file) -> list:
    if prompts_file is None:
        return DEFAULT_PROMPTS
    # A missing file used to fall back to DEFAULT_PROMPTS silently.
    return [ln.strip() for ln in Path(prompts_file).read_text(encoding="utf-8").split("\n") if ln.strip()]


def claim_run_dir(run_dir: Path) -> Path:
    """Create run_dir, refusing any existing path (even an empty directory)."""
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; infer.py never writes into an existing "
                              "run directory. Choose a new --run_dir.")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_new_image(image: Image.Image, path: Path) -> None:
    with open(path, "xb") as handle:  # "x": fail rather than overwrite
        image.save(handle, format="PNG")


def save_new_text(text: str, path: Path) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def load_base_pipeline(model_id: str, device: str = "cuda", dtype: str = None,
                       revision=None, variant="auto", local_files_only=False):
    import torch
    from diffusers import DiffusionPipeline

    torch_dtype = getattr(torch, dtype) if dtype else (torch.float16 if device == "cuda" else torch.float32)
    options = {"revision": revision, "local_files_only": local_files_only,
               "torch_dtype": torch_dtype, "use_safetensors": True}
    # Explicitly pinned experiments must not silently load a different weight
    # variant. Legacy auto retains support for local tiny models without fp16 files.
    if variant != "auto":
        if variant == "fp16":
            options["variant"] = "fp16"
        pipe = DiffusionPipeline.from_pretrained(model_id, **options)
    else:
        try:
            pipe = DiffusionPipeline.from_pretrained(model_id, variant="fp16", **options)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(model_id, **options)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_images(pipe, prompts: list[str], num_images: int, steps: int,
                    guidance_scale: float, seed: int, resolution=None) -> list[Image.Image]:
    import torch

    all_images = []
    for prompt in prompts:
        # One CPU generator per image (seed + k): identical noise on any device, and
        # image k of a prompt does not depend on earlier prompts or batch size.
        generators = [torch.Generator(device="cpu").manual_seed(seed + k) for k in range(num_images)]
        size = {} if resolution is None else {"height": resolution, "width": resolution}
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_images_per_prompt=num_images,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generators,
            **size,
        )
        all_images.extend(result.images)
    return all_images


def make_comparison_grid(base_imgs: list[Image.Image], lora_imgs: list[Image.Image],
                          prompts: list[str], num_per_prompt: int) -> Image.Image:
    """
    Lays out a grid: [BASE row | LORA row] for each prompt.
    Prompts run vertically; base/lora run horizontally in pairs.
    """
    assert len(base_imgs) == len(lora_imgs)
    thumb = 256
    cols = num_per_prompt * 2   # base columns + lora columns
    rows = len(prompts)
    grid = Image.new("RGB", (cols * thumb, rows * thumb), color=(240, 240, 240))

    for prompt_idx in range(rows):
        for img_idx in range(num_per_prompt):
            # Base image
            base = base_imgs[prompt_idx * num_per_prompt + img_idx].resize((thumb, thumb))
            grid.paste(base, (img_idx * thumb, prompt_idx * thumb))
            # LoRA image
            lora = lora_imgs[prompt_idx * num_per_prompt + img_idx].resize((thumb, thumb))
            grid.paste(lora, ((num_per_prompt + img_idx) * thumb, prompt_idx * thumb))

    return grid


def main(argv=None):
    args = parse_args(argv)
    if args.base_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.base_revision):
        raise ValueError("--base_revision must be a full 40-character commit")
    if args.resolution is not None and (args.resolution <= 0 or args.resolution % 8):
        raise ValueError("--resolution must be positive and a multiple of 8")
    prompts = load_prompts(args.prompts_file)
    base_prompts = load_prompts(args.base_prompts_file) if args.base_prompts_file else prompts
    if len(base_prompts) != len(prompts):
        raise ValueError("--base_prompts_file must have one line per prompt in --prompts_file")
    lora_file = Path(args.lora_weights) / args.weight_name
    if not lora_file.exists():
        raise FileNotFoundError(f"{lora_file} not found; train.py writes it next to the PEFT adapter")
    # Hash before generation, so the manifest names the adapter that was actually loaded.
    lora_sha256 = hashlib.sha256(lora_file.read_bytes()).hexdigest()
    run_dir = claim_run_dir(args.run_dir)  # before any model is loaded

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on {len(prompts)} prompts × {args.num_images} images × 2 models")

    # ── Base model ──────────────────────────────────────────────────────────
    print("\n[1/2] Generating base model images...")
    load_options = {"revision": args.base_revision, "variant": args.weight_variant,
                    "local_files_only": args.local_files_only}
    base_pipe = load_base_pipeline(args.base_model, device, args.dtype, **load_options)
    scheduler = type(base_pipe.scheduler).__name__
    base_images = generate_images(base_pipe, base_prompts, args.num_images, args.steps,
                                  args.guidance_scale, args.seed, args.resolution)
    del base_pipe
    torch.cuda.empty_cache()

    # ── LoRA fine-tuned model ───────────────────────────────────────────────
    print("[2/2] Generating LoRA fine-tuned images...")
    lora_pipe = load_base_pipeline(args.base_model, device, args.dtype, **load_options)
    lora_pipe.load_lora_weights(args.lora_weights, weight_name=args.weight_name)
    lora_images = generate_images(lora_pipe, prompts, args.num_images, args.steps,
                                  args.guidance_scale, args.seed, args.resolution)
    del lora_pipe
    torch.cuda.empty_cache()

    # ── Compose and save grid ───────────────────────────────────────────────
    grid = make_comparison_grid(base_images, lora_images, prompts, args.num_images)
    save_new_image(grid, run_dir / "grid.png")
    print(f"\nComparison grid saved to {run_dir / 'grid.png'}")
    print("Left columns = base model | Right columns = LoRA fine-tuned")

    # Also save individual images for results writeup
    for i, img in enumerate(base_images):
        save_new_image(img, run_dir / f"base_{i:03d}.png")
    for i, img in enumerate(lora_images):
        save_new_image(img, run_dir / f"lora_{i:03d}.png")
    print(f"Individual images saved to {run_dir}/")

    pairs = [{"prompt_index": p, "image_index": k, "seed": args.seed + k,
              "base_prompt": base_prompts[p], "lora_prompt": prompts[p],
              "base_image": f"base_{p * args.num_images + k:03d}.png",
              "lora_image": f"lora_{p * args.num_images + k:03d}.png"}
             for p in range(len(prompts)) for k in range(args.num_images)]
    manifest = {"base_model": str(args.base_model), "lora_file": str(lora_file),
                "base_revision": args.base_revision, "weight_variant": args.weight_variant,
                "local_files_only": args.local_files_only, "resolution": args.resolution,
                "lora_sha256": lora_sha256,
                "negative_prompt": NEGATIVE_PROMPT, "steps": args.steps,
                "guidance_scale": args.guidance_scale, "scheduler": scheduler,
                "device": device, "dtype": args.dtype, "torch": torch.__version__,
                "pairs": pairs}
    save_new_text(json.dumps(manifest, indent=2) + "\n", run_dir / "pairs.json")


if __name__ == "__main__":
    main()
