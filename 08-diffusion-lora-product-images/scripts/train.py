"""
LoRA fine-tuning launcher for SDXL on product images.

Run with accelerate for multi-GPU or mixed-precision support:
  accelerate launch scripts/train.py --config configs/lora_config.yaml

Architecture:
  - Loads base SDXL components (two text encoders, UNet, VAE)
  - Injects PEFT LoRA adapters into U-Net attention/feed-forward layers
  - Freezes all other weights
  - Trains with standard denoising diffusion loss
  - Tracks a deterministic validation denoising loss on held-out *validation
    products* and keeps the best adapter in <output_dir>/best
  - Saves seeded validation images at checkpoints
  - Resumes from the latest checkpoint with training.resume_from_checkpoint: latest
  - Saves LoRA weights (not full model) — much smaller checkpoint

CPU smoke test (no weights downloaded): build a tiny pipeline with
scripts/make_tiny_sdxl.py and point model.base_model_id at it.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

# Allow running as `accelerate launch scripts/train.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_loader import build_dataloaders
from sdxl_runtime import component_load_options, require_finite_loss
from adapter_checkpoint import register_adapter_checkpoint_hooks

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_args():
    parser = argparse.ArgumentParser(description="SDXL LoRA fine-tuning on product images")
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_dtype(name: str) -> torch.dtype:
    if name not in DTYPES:
        raise ValueError(f"torch_dtype must be one of {sorted(DTYPES)}, got {name!r}")
    return DTYPES[name]


def build_lora_unet(unet: UNet2DConditionModel, cfg: dict) -> UNet2DConditionModel:
    """Inject LoRA adapters into U-Net and freeze everything else."""
    lora_cfg = LoraConfig(
        r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
    )
    unet = get_peft_model(unet, lora_cfg)
    # Keep trainable LoRA weights in fp32 even when the frozen base is half precision;
    # AdamW updates on fp16 weights are numerically fragile.
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    unet.print_trainable_parameters()
    return unet


def save_lora(peft_unet, directory) -> None:
    """Save the adapter in both PEFT and diffusers format.

    infer.py uses pipeline.load_lora_weights(), which silently loads nothing from
    PEFT's "base_model.model."-prefixed keys. The diffusers file also stores the
    LoRA config so alpha/r scaling is reproduced instead of defaulting to alpha=r.
    """
    directory = Path(directory)
    state = {k.removeprefix("base_model.model."): v
             for k, v in get_peft_model_state_dict(peft_unet).items()}
    if not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise FloatingPointError("Non-finite LoRA weights; adapter export refused")
    peft_unet.save_pretrained(directory)
    StableDiffusionXLPipeline.save_lora_weights(
        directory, unet_lora_layers=convert_state_dict_to_diffusers(state),
        unet_lora_adapter_metadata=peft_unet.peft_config["default"].to_dict())


def encode_prompt_sdxl(batch, text_encoder, text_encoder_2, device, dtype):
    """Encode text with both SDXL text encoders and return concatenated embeddings."""
    # Encoder 1 (CLIP-L): penultimate hidden state, shape [B, 77, 768]
    prompt_embeds_1 = text_encoder(
        batch["input_ids"].to(device),
        output_hidden_states=True,
    ).hidden_states[-2]

    # Encoder 2 (OpenCLIP-G): penultimate hidden state + pooled output
    enc2_out = text_encoder_2(
        batch["input_ids_2"].to(device),
        output_hidden_states=True,
    )
    prompt_embeds_2 = enc2_out.hidden_states[-2]   # [B, 77, 1280]
    pooled_embeds = enc2_out[0]                    # [B, 1280]

    # SDXL U-Net cross-attention expects [B, 77, 2048]
    encoder_hidden_states = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
    return encoder_hidden_states.to(dtype), pooled_embeds.to(dtype)


def sdxl_time_ids(batch, resolution, device, dtype):
    """[orig_h, orig_w, crop_top, crop_left, target_h, target_w] per sample."""
    bsz = batch["pixel_values"].shape[0]
    target = torch.tensor([resolution, resolution], device=device, dtype=dtype).repeat(bsz, 1)
    original_size = batch["original_size"].to(device=device, dtype=dtype)
    crop_top_left = batch["crop_top_left"].to(device=device, dtype=dtype)
    return torch.cat([original_size, crop_top_left, target], dim=1)


def denoising_loss(unet, vae, text_encoder, text_encoder_2, noise_scheduler, batch, cfg,
                   device, dtype, generator=None):
    pixel_values = batch["pixel_values"].to(device, dtype=vae.dtype)
    latents = vae.encode(pixel_values).latent_dist.sample(generator=generator)
    latents = (latents * vae.config.scaling_factor).to(dtype)
    # Draw on the generator's device (CPU for the fixed validation stream), then move:
    # sampling a CUDA/MPS tensor from a CPU generator raises.
    rng_device = generator.device if generator is not None else latents.device
    noise = torch.randn(latents.shape, generator=generator, device=rng_device,
                        dtype=latents.dtype).to(latents.device)
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                              generator=generator, device=rng_device, dtype=torch.long).to(latents.device)
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    encoder_hidden_states, pooled_embeds = encode_prompt_sdxl(
        batch, text_encoder, text_encoder_2, device, dtype)
    added_cond_kwargs = {"text_embeds": pooled_embeds,
                         "time_ids": sdxl_time_ids(batch, cfg["dataset"]["resolution"], device, dtype)}
    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states,
                      added_cond_kwargs=added_cond_kwargs).sample
    return torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")


@torch.no_grad()
def validation_loss(unet, vae, text_encoder, text_encoder_2, noise_scheduler, val_loader, cfg,
                    device, dtype):
    """Denoising loss on validation products with fixed noise and timesteps.

    The same generator seed every call makes values comparable across steps, so
    it can pick the checkpoint without touching the test products.
    """
    unet.eval()
    generator = torch.Generator(device="cpu").manual_seed(cfg["training"]["seed"])
    losses = []
    for batch in val_loader:
        loss = denoising_loss(unet, vae, text_encoder, text_encoder_2, noise_scheduler, batch, cfg,
                              device, dtype, generator=generator)
        losses.append(loss.item())
    unet.train()
    return sum(losses) / len(losses)


def run_validation(unet, text_encoder, text_encoder_2, tokenizer, tokenizer_2,
                   vae, noise_scheduler, cfg, step, accelerator, dtype):
    """Generate seeded validation images and save to disk."""
    val_cfg = cfg["validation"]
    unwrapped_unet = accelerator.unwrap_model(unet)

    pipeline = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        tokenizer=tokenizer,
        tokenizer_2=tokenizer_2,
        unet=unwrapped_unet,
        # DDPM needs ~1000 sampling steps; Euler is the standard few-step SDXL sampler.
        scheduler=EulerDiscreteScheduler.from_config(noise_scheduler.config),
    ).to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    generator = torch.Generator(device="cpu").manual_seed(cfg["training"]["seed"])
    images = pipeline(
        prompt=val_cfg["prompt"],
        negative_prompt=val_cfg["negative_prompt"],
        num_images_per_prompt=val_cfg["num_validation_images"],
        num_inference_steps=val_cfg["num_inference_steps"],
        guidance_scale=val_cfg["guidance_scale"],
        height=cfg["dataset"]["resolution"],
        width=cfg["dataset"]["resolution"],
        generator=generator,
    ).images

    output_dir = Path(cfg["training"]["output_dir"]) / f"validation_step_{step}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images):
        img.save(output_dir / f"val_{i:02d}.png")
    print(f"  Validation images saved to {output_dir}")

    del pipeline


def find_resume_checkpoint(cfg: dict):
    resume = cfg["training"].get("resume_from_checkpoint")
    if not resume:
        return None
    if resume != "latest":
        return Path(resume)
    checkpoints = sorted(Path(cfg["training"]["output_dir"]).glob("checkpoint-*"),
                         key=lambda p: int(p.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def main():
    args = parse_args()
    cfg = load_config(args.config)
    started = time.time()

    accelerator = Accelerator(
        mixed_precision=cfg["training"]["mixed_precision"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        log_with=cfg["logging"]["report_to"],
        project_dir=cfg["training"]["output_dir"],
        # Shuffle order becomes a function of (seed, epoch), so skip_first_batches
        # after a resume skips exactly the batches the interrupted run consumed.
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),
    )
    if cfg["logging"]["report_to"]:
        # Without init_trackers, accelerator.log() silently records nothing.
        accelerator.init_trackers(cfg["logging"].get("run_name", "sdxl-lora"))

    set_seed(cfg["training"]["seed"])

    # ── Load model components ──────────────────────────────────────────────────
    model_id = cfg["model"]["base_model_id"]
    component_options = component_load_options(cfg["model"])
    weight_options = component_load_options(cfg["model"], weights=True)
    dtype = resolve_dtype(cfg["model"]["torch_dtype"])
    # The stock SDXL VAE overflows to NaN in fp16; keep it in fp32 unless told otherwise.
    vae_dtype = resolve_dtype(cfg["model"].get("vae_dtype", "float32"))

    # SDXL requires two tokenizers and two text encoders
    tokenizer   = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", **component_options)
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2", **component_options)

    text_encoder = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=dtype, **weight_options
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        model_id, subfolder="text_encoder_2", torch_dtype=dtype, **weight_options
    )
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=vae_dtype, **weight_options)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype, **weight_options)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", **component_options)

    # Freeze everything — only LoRA adapter params will be updated
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet = build_lora_unet(unet, cfg)

    if cfg["training"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()

    # ── Dataset & Optimizer ────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        metadata_csv=cfg["dataset"]["metadata_file"],
        tokenizer=tokenizer,
        tokenizer_2=tokenizer_2,
        resolution=cfg["dataset"]["resolution"],
        train_batch_size=cfg["training"]["train_batch_size"],
        seed=cfg["training"]["seed"],
        center_crop=cfg["dataset"].get("center_crop", True),
        random_flip=cfg["dataset"].get("random_flip", True),
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, unet.parameters()),
        lr=cfg["training"]["learning_rate"],
    )

    # The prepared scheduler only advances on real optimizer steps (it skips
    # accumulation micro-steps) and steps once per process, so scale by the
    # number of processes, not by gradient_accumulation_steps. Scaling by the
    # latter left the cosine schedule ~4x too long, so the LR barely decayed.
    lr_scheduler = get_scheduler(
        cfg["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=cfg["training"]["lr_warmup_steps"] * accelerator.num_processes,
        num_training_steps=cfg["training"]["max_train_steps"] * accelerator.num_processes,
    )

    unet, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_loader, lr_scheduler
    )
    if cfg["training"].get("adapter_only_checkpoints", False):
        register_adapter_checkpoint_hooks(accelerator)
    device = accelerator.device
    vae.to(device)
    text_encoder.to(device)
    text_encoder_2.to(device)

    updates_per_epoch = math.ceil(len(train_loader) / cfg["training"]["gradient_accumulation_steps"])
    # max_train_steps is authoritative, as in diffusers' trainers: the LR schedule is
    # sized for it, so the epoch count must cover it. Previously the loop stopped at
    # num_train_epochs (250 of 2000 steps for 100 images at accumulation 4), leaving
    # the cosine LR at 0.985 of peak.
    num_epochs = math.ceil(cfg["training"]["max_train_steps"] / updates_per_epoch)
    if num_epochs != cfg["training"].get("num_train_epochs"):
        print(f"Training for {num_epochs} epochs to reach max_train_steps="
              f"{cfg['training']['max_train_steps']} (config num_train_epochs is ignored)")
    output_dir = Path(cfg["training"]["output_dir"])
    state_file = output_dir / "train_state.json"

    # ── Resume ─────────────────────────────────────────────────────────────────
    global_step, first_epoch, skip_batches = 0, 0, 0
    history, best = [], {"step": None, "val_loss": None}
    resume_path = find_resume_checkpoint(cfg)
    if resume_path is not None:
        accelerator.load_state(str(resume_path))
        global_step = int(resume_path.name.split("-")[1])
        first_epoch, done = divmod(global_step, updates_per_epoch)
        skip_batches = done * cfg["training"]["gradient_accumulation_steps"]
        if (resume_path / "train_state.json").exists():
            saved = json.loads((resume_path / "train_state.json").read_text())
            history, best = saved["history"], saved["best"]
        print(f"Resumed from {resume_path} at step {global_step}")

    # ── Training loop ──────────────────────────────────────────────────────────
    progress_bar = tqdm(
        total=cfg["training"]["max_train_steps"],
        initial=global_step,
        disable=not accelerator.is_local_main_process,
    )

    for epoch in range(first_epoch, num_epochs):
        unet.train()
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)
        train_loader.dataset.set_epoch(epoch)
        loader = train_loader
        if epoch == first_epoch and skip_batches:
            loader = accelerator.skip_first_batches(train_loader, skip_batches)
        for batch in loader:
            with accelerator.accumulate(unet):
                loss = denoising_loss(unet, vae, text_encoder, text_encoder_2, noise_scheduler,
                                      batch, cfg, device, dtype)
                require_finite_loss(loss.detach().float().item())
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "step": global_step})
                accelerator.log({"train_loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)

                # Validation
                if global_step % cfg["validation"]["validation_steps"] == 0 and accelerator.is_main_process:
                    record = {"step": global_step, "train_loss": loss.item(),
                              "lr": lr_scheduler.get_last_lr()[0]}
                    if val_loader is not None:
                        record["val_loss"] = validation_loss(
                            unet, vae, text_encoder, text_encoder_2, noise_scheduler, val_loader,
                            cfg, device, dtype)
                        accelerator.log({"val_loss": record["val_loss"]}, step=global_step)
                        if best["val_loss"] is None or record["val_loss"] < best["val_loss"]:
                            best = {"step": global_step, "val_loss": record["val_loss"]}
                            save_lora(accelerator.unwrap_model(unet), output_dir / "best")
                    history.append(record)
                    print(json.dumps(record))
                    run_validation(
                        unet, text_encoder, text_encoder_2, tokenizer, tokenizer_2,
                        vae, noise_scheduler, cfg, global_step, accelerator, dtype,
                    )
                    unet.train()

                # Checkpoint
                if global_step % cfg["training"]["checkpointing_steps"] == 0:
                    save_path = output_dir / f"checkpoint-{global_step}"
                    accelerator.save_state(str(save_path))
                    if accelerator.is_main_process:
                        (save_path / "train_state.json").write_text(
                            json.dumps({"history": history, "best": best}, indent=2))
                    print(f"\nCheckpoint saved: {save_path}")

            if global_step >= cfg["training"]["max_train_steps"]:
                break

        if global_step >= cfg["training"]["max_train_steps"]:
            break

    # ── Save LoRA weights ──────────────────────────────────────────────────────
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora(accelerator.unwrap_model(unet), cfg["training"]["output_dir"])
        metadata_path = Path(cfg["dataset"]["metadata_file"])
        manifest = {
            "job": "DIFF-08", "status": "completed", "final_step": global_step,
            "finite_training_loss_checked": True, "finite_adapter_weights_checked": True,
            "best": best, "history": history,
            "config": cfg,
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "train_seconds_this_session": round(time.time() - started, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        }
        state_file.write_text(json.dumps(manifest, indent=2, default=str))
        print(f"\nLoRA weights saved to {cfg['training']['output_dir']}")
        print("NEXT STEP: run infer.py to compare base vs. fine-tuned outputs.")

    accelerator.end_training()


if __name__ == "__main__":
    main()
