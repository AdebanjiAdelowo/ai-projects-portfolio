"""Validate the proposed Kaggle smoke specification; do not launch or download.

Default operation is CPU-only specification checking. --host additionally checks
the actual GPU host, and requires a separate explicit approval environment flag.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/identity_kaggle_smoke_plan_v1.json"
CONFIG = ROOT / "configs/identity_kaggle_smoke_v1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_spec(plan, config, registry):
    require(plan["platform"] == "kaggle_free_t4x2" and plan["gpu_index"] == 0, "Unexpected platform")
    require(plan["owner_execution_approved"] is False, "Proposal must not claim execution approval")
    require(plan["subject"] in registry["roles"]["development"], "Final/unknown subject in smoke")
    require(plan["max_wall_seconds"] == 2700 and plan["max_training_optimizer_updates"] == 6,
            "Smoke budget changed")
    require(config["model"]["base_model_id"] == plan["model"]["id"]
            and config["model"]["revision"] == plan["model"]["revision"], "Base model pin differs")
    require(config["model"]["variant"] == "fp16" and config["model"]["local_files_only"] is True,
            "Model must use the staged fp16 files offline")
    require(config["model"]["vae_dtype"] == "float32", "VAE must remain fp32")
    require(config["dataset"]["random_flip"] is False and config["dataset"]["resolution"] == 512,
            "Smoke image policy changed")
    train = config["training"]
    require(train["max_train_steps"] == 4 and train["checkpointing_steps"] == 2
            and train["train_batch_size"] == train["gradient_accumulation_steps"] == 1,
            "Training exceeds smoke profile")
    require(config["validation"]["validation_steps"] > train["max_train_steps"],
            "Unexpected generation during training")
    require(config["lora"]["rank"] == config["lora"]["alpha"] == 4
            and not config["lora"]["train_text_encoder"], "Adapter smoke scope changed")
    require(plan["model"]["selected_download_bytes"] == sum(f["bytes"] for f in plan["model"]["files"]),
            "Model download estimate differs")
    return {"specification_valid": True, "execution_started": False,
            "platform": plan["platform"], "subject": plan["subject"],
            "max_wall_seconds": plan["max_wall_seconds"],
            "model_download_bytes": plan["model"]["selected_download_bytes"]}


def check_resources(stats, plan):
    require("T4" in stats["gpu_name"], "Approved proposal expects a T4")
    require(stats["gpu_free_bytes"] >= plan["min_free_vram_bytes"], "Insufficient free GPU 0 memory")
    require(stats["disk_free_bytes"] >= plan["min_free_disk_bytes"], "Insufficient disk")
    require(stats["host_available_bytes"] >= plan["min_available_host_ram_bytes"], "Insufficient host RAM")


def host_stats():
    # This is a guard against accidentally using local Mac resources. No model
    # imports/loads or network calls happen, even in approved host-check mode.
    require(os.environ.get("DIFF08_SMOKE_APPROVED") == "yes", "GPU host check requires explicit approval")
    require(Path("/kaggle/working").is_dir(), "Only the approved Kaggle host may run this check")
    import torch
    require(torch.cuda.is_available(), "No CUDA GPU available")
    free, _ = torch.cuda.mem_get_info(0)
    mem = {line.split(':')[0]: int(line.split()[1]) * 1024
           for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
    return {"gpu_name": torch.cuda.get_device_name(0), "gpu_free_bytes": free,
            "disk_free_bytes": shutil.disk_usage('/kaggle/working').free,
            "host_available_bytes": mem['MemAvailable'], "torch": torch.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    registry_path = ROOT / "configs/identity_subject_registry_v1.json"
    require(hashlib.sha256(registry_path.read_bytes()).hexdigest() == plan["registry_sha256"],
            "Subject registry differs")
    result = check_spec(plan, json.loads(CONFIG.read_text()), json.loads(registry_path.read_text()))
    if args.host:
        stats = host_stats()
        check_resources(stats, plan)
        result["host_preflight"] = stats
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
