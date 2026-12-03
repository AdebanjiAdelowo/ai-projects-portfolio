"""Private, bounded single-T4 eyewear experiment. See GPU_RUNBOOK.md."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


def stage_input(input_root, destination, expected):
    """Check all submitted bytes before staging either Kaggle mount form."""
    if not expected or any(
        not (destination / name).resolve().is_relative_to(destination.resolve())
        for name in expected
    ):
        raise ValueError("Missing or invalid pinned input inventory")
    archives = list(input_root.rglob("diff08-eyewear-source.zip"))
    if archives:
        if len(archives) != 1:
            raise ValueError("Expected one private eyewear archive")
        with ZipFile(archives[0]) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError("Private archive inventory differs")
            contents = {name: archive.read(name) for name in expected}
    else:
        roots = [path.parent.parent for path in input_root.rglob("eyewear_identity_v1.json")
                 if path.parent.name == "configs"]
        if len(roots) != 1:
            raise ValueError("Expected one expanded private eyewear bundle")
        root = roots[0].resolve()
        contents = {}
        for name in expected:
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Unexpected input path: {name}")
            contents[name] = path.read_bytes()
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"Input hash mismatch: {name}")
    destination.mkdir(exist_ok=False)
    for name, data in contents.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    if os.environ.get("DIFF08_EYEWEAR_APPROVED") != "yes":
        raise RuntimeError("Eyewear training requires explicit budget approval")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    started = time.monotonic()
    work = Path("/kaggle/working/eyewear")
    work.mkdir(exist_ok=False)
    source = Path("/tmp/diff08-eyewear-source")
    inventory = json.loads(os.environ["DIFF08_EYEWEAR_FILE_HASHES"])
    stage_input(Path("/kaggle/input"), source, inventory)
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
