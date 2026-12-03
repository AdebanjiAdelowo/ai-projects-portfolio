"""Private, bounded single-T4 eyewear experiment. See GPU_RUNBOOK.md."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


def main():
    if os.environ.get("DIFF08_EYEWEAR_APPROVED") != "yes":
        raise RuntimeError("Eyewear training requires explicit budget approval")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    started = time.monotonic()
    work = Path("/kaggle/working/eyewear")
    work.mkdir(exist_ok=False)
    mounts = list(Path("/kaggle/input").rglob("diff08-eyewear-source.zip"))
    if len(mounts) != 1:
        raise RuntimeError("Attach exactly one private eyewear input bundle")
    source = Path("/tmp/diff08-eyewear-source")
    with ZipFile(mounts[0]) as bundle:
        bundle.extractall(source)
    sys.path.insert(0, str(source / "scripts"))
    os.environ["DIFF08_SMOKE_APPROVED"] = "yes"
    from identity_smoke_preflight import check_resources, host_stats
    from kaggle_runtime_overlay import prepare_overlay
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("The eyewear job requires exactly one visible GPU")
    plan = json.loads((source / "configs/identity_kaggle_smoke_plan_v1.json").read_text())
    stats = host_stats()
    check_resources(stats, plan)
    (work / "host_before.json").write_text(json.dumps(stats, indent=2))
    profile = json.loads((source / "configs/kaggle_runtime_py313.json").read_text())
    python = prepare_overlay(source, work / "environment", profile)

    def run(script, *args):
        timeout = 1700 - (time.monotonic() - started)
        subprocess.run([python, source / "scripts" / script, *args], cwd=source,
                       check=True, timeout=max(1, timeout))

    run("prepare_eyewear.py", "--photos", source / "photos",
        "--output", work / "experiment", "--training-images-only")
    experiment = work / "experiment"
    run("train.py", "--config", experiment / "train.json")
    config = json.loads((experiment / "train.json").read_text())
    model = config["model"]
    settings = json.loads((source / "configs/eyewear_identity_v1.json").read_text())["evaluation"]
    seeds = settings["seeds"]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("Frozen seeds must be contiguous for the inference CLI")
    run("infer.py", "--base_model", model["base_model_id"], "--base_revision",
        model["revision"], "--weight_variant", model["variant"],
        "--resolution", str(settings["resolution"]), "--steps", str(settings["steps"]),
        "--num_images", str(len(seeds)), "--seed", str(seeds[0]), "--device", "cuda",
        "--guidance_scale", str(settings["guidance_scale"]),
        "--dtype", "float16", "--lora_weights", experiment / "adapter",
        "--prompts_file", experiment / "prompts.txt", "--run_dir", work / "pairs")
    (work / "elapsed.json").write_text(json.dumps({"worker_seconds": time.monotonic() - started}))


if __name__ == "__main__":
    main()
