"""Opt-in CPU smoke test of train.py / infer.py on a tiny random SDXL (no downloads).

Skipped unless torch, diffusers, peft and accelerate are installed and
TINY_SDXL_TOKENIZER_DIR points at a directory with CLIP vocab.json and
merges.txt. CI does not install the training stack, so it skips there; run it
locally or on the GPU host before a real job:
  TINY_SDXL_TOKENIZER_DIR=... ACCELERATE_USE_CPU=true pytest tests/test_train_smoke.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

for module in ("torch", "diffusers", "peft", "accelerate", "torchvision", "yaml"):
    pytest.importorskip(module)
TOKENIZER_DIR = os.environ.get("TINY_SDXL_TOKENIZER_DIR")
if not TOKENIZER_DIR or not (Path(TOKENIZER_DIR) / "vocab.json").exists():
    pytest.skip("Set TINY_SDXL_TOKENIZER_DIR to a CLIP tokenizer directory", allow_module_level=True)

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "ACCELERATE_USE_CPU": "true", "HF_HUB_OFFLINE": "1"}


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True,
                          text=True, env=ENV, cwd=ROOT)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    work = tmp_path_factory.mktemp("sdxl")
    run(ROOT / "scripts" / "make_tiny_sdxl.py", "--tokenizer-dir", TOKENIZER_DIR,
        "--output-dir", work / "model", "--data-dir", work / "data")
    run(ROOT / "scripts" / "split_products.py", "--metadata", work / "data" / "curated_products.csv",
        "--output-dir", work / "data" / "splits", "--training-metadata", work / "data" / "metadata.csv",
        "--check-image-content")
    cfg = yaml.safe_load((ROOT / "configs" / "lora_config.yaml").read_text())
    cfg["model"]["base_model_id"] = str(work / "model")
    cfg["dataset"].update(metadata_file=str(work / "data" / "metadata.csv"), resolution=32)
    cfg["lora"]["target_modules"] = ["to_q", "to_k", "to_v", "to_out.0"]
    # 8 training images at accumulation 2 give 4 optimizer steps per epoch, so 6 steps
    # need a second epoch that num_train_epochs=1 would cut off (it used to stop at 4).
    cfg["training"].update(output_dir=str(work / "out"), max_train_steps=6, num_train_epochs=1,
                           gradient_accumulation_steps=2, lr_warmup_steps=1, checkpointing_steps=2,
                           gradient_checkpointing=False)
    cfg["validation"].update(validation_steps=2, num_inference_steps=2, num_validation_images=1)
    cfg["logging"]["report_to"] = None
    config = work / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    return work, cfg, config


def test_train_resume_and_infer(setup):
    import shutil

    import torch
    from safetensors.torch import load_file

    work, cfg, config = setup
    run(ROOT / "scripts" / "train.py", "--config", config)
    full = work / "full"
    shutil.copytree(work / "out", full)
    state = json.loads((full / "train_state.json").read_text())
    assert state["final_step"] == 6 and state["best"]["step"] is not None
    assert [r["step"] for r in state["history"]] == [2, 4, 6]
    assert state["history"][-1]["lr"] == pytest.approx(0.0, abs=1e-12)  # cosine reaches zero
    assert (full / "pytorch_lora_weights.safetensors").exists()

    # Resume mid-epoch from step 2 and run across the epoch boundary.
    for name in ("checkpoint-4", "checkpoint-6", "best", "adapter_model.safetensors",
                 "train_state.json", "pytorch_lora_weights.safetensors"):
        target = work / "out" / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    cfg["training"]["resume_from_checkpoint"] = "latest"
    config.write_text(yaml.safe_dump(cfg))
    run(ROOT / "scripts" / "train.py", "--config", config)
    a, b = load_file(full / "adapter_model.safetensors"), load_file(work / "out" / "adapter_model.safetensors")
    assert all(torch.equal(a[k], b[k]) for k in a), "resumed run must match the uninterrupted run"

    run(ROOT / "scripts" / "infer.py", "--base_model", work / "model", "--lora_weights", full,
        "--output", work / "infer" / "grid.png", "--num_images", "1", "--steps", "2", "--device", "cpu")
    assert (work / "infer" / "grid.png").exists()
    pairs = json.loads((work / "infer" / "pairs.json").read_text())
    assert len(pairs["pairs"]) == 4 and {p["seed"] for p in pairs["pairs"]} == {42}
    assert all(p["base_prompt"] == p["lora_prompt"] for p in pairs["pairs"])
    # Same prompt and noise: any difference comes from the loaded adapter.
    import numpy as np
    from PIL import Image
    first = pairs["pairs"][0]
    base, lora = (np.asarray(Image.open(work / "infer" / first[k]))
                  for k in ("base_image", "lora_image"))
    assert not np.array_equal(base, lora), "LoRA images must differ from base images"


def test_infer_loading_path_reproduces_trained_adapter(setup):
    import torch
    from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import PeftModel

    work, _, _ = setup
    adapter = work / "full"
    if not adapter.exists():
        pytest.skip("depends on test_train_resume_and_infer")
    torch.manual_seed(0)
    inputs = (torch.randn(1, 4, 8, 8), torch.tensor([500]), torch.randn(1, 77, 32))
    cond = {"text_embeds": torch.randn(1, 16), "time_ids": torch.tensor([[64.0, 64, 0, 0, 32, 32]])}
    peft = PeftModel.from_pretrained(UNet2DConditionModel.from_pretrained(work / "model", subfolder="unet"),
                                     adapter).eval()
    pipe = StableDiffusionXLPipeline.from_pretrained(work / "model")
    pipe.load_lora_weights(adapter)
    with torch.no_grad():
        expected = peft(*inputs, added_cond_kwargs=cond).sample
        actual = pipe.unet.eval()(*inputs, added_cond_kwargs=cond).sample
    assert sum("lora" in n for n, _ in pipe.unet.named_parameters()) > 0
    assert torch.allclose(expected, actual, atol=1e-6)
