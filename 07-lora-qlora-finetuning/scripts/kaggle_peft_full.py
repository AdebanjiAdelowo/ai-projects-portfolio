"""Matched full LoRA and QLoRA run on one T4, with the test partition read only after selection."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
REVISION = "9213176726f574b556790deb65791e0c5aa438b6"
DEADLINE_SECONDS = 12000
TRAIN_ARGS = ("--max-steps", 600, "--warmup-steps", 30, "--batch-size", 4,
              "--grad-accum", 4, "--eval-every", 50, "--keep-checkpoints", 2)


def verify_split(path, name, manifest):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["files_sha256"][f"{name}.jsonl"]:
        raise RuntimeError(f"Frozen split hash differs: {name}")
    if content.count(b"\n") != manifest["counts"][name]:
        raise RuntimeError(f"Frozen split count differs: {name}")


def orchestrate(trainval_dir, test_file, work, scratch, invoke, manifest, timings,
                model_args=(), train_args=()):
    """Train both methods without the test file, freeze the selection, then evaluate on test."""
    trainval_dir, test_file, work, scratch = map(Path, (trainval_dir, test_file, work, scratch))
    if (trainval_dir / "test.jsonl").exists() or test_file.parent == trainval_dir:
        raise RuntimeError("The test partition must be mounted separately from training data")
    for name in ("train", "validation"):
        verify_split(trainval_dir / f"{name}.jsonl", name, manifest)

    train_dir = scratch / "trainval"
    train_dir.mkdir(parents=True, exist_ok=False)
    for name in ("train.jsonl", "validation.jsonl"):
        shutil.copyfile(trainval_dir / name, train_dir / name)
    (train_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    work.mkdir(parents=True, exist_ok=True)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))

    for method in ("lora", "qlora"):
        started = time.monotonic()
        invoke("train", "--method", method, *model_args, "--data-dir", train_dir,
               "--output-dir", work / method, *train_args)
        timings[method] = {"train_elapsed_seconds": time.monotonic() - started}

    selection = {}
    for method in ("lora", "qlora"):
        run = json.loads((work / method / "run_manifest.json").read_text())
        best = work / method / "best" / "adapter_model.safetensors"
        selection[method] = {"best": run["best"],
                             "adapter_sha256": hashlib.sha256(best.read_bytes()).hexdigest()}
    (work / "selection.json").write_text(json.dumps(selection, indent=2))

    eval_dir = scratch / "eval"
    eval_dir.mkdir(exist_ok=False)
    for name in ("train.jsonl", "validation.jsonl"):
        shutil.copyfile(train_dir / name, eval_dir / name)
    verify_split(test_file, "test", manifest)
    shutil.copyfile(test_file, eval_dir / "test.jsonl")
    for method in ("lora", "qlora"):
        adapter = work / method / "best" / "adapter_model.safetensors"
        if hashlib.sha256(adapter.read_bytes()).hexdigest() != selection[method]["adapter_sha256"]:
            raise RuntimeError(f"Selected {method} adapter changed after selection")
        baseline = ["--baseline", work / "lora" / "evaluation.json"] if method == "qlora" else []
        started = time.monotonic()
        invoke("evaluate", "--method", method, *model_args, "--data-dir", eval_dir,
               "--adapter", work / method / "best", "--output", work / method / "evaluation.json",
               *baseline)
        timings[method]["eval_elapsed_seconds"] = time.monotonic() - started


def run(runner_source, requirements, expected_manifest):
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from kaggle_secrets import UserSecretsClient
    import torch

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The full run requires one visible T4")
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    trains = list(Path("/kaggle/input").rglob("train.jsonl"))
    tests = list(Path("/kaggle/input").rglob("test.jsonl"))
    if len(trains) != 1 or len(tests) != 1:
        raise RuntimeError("Expected one training mount and one separate test mount")

    work = Path("/kaggle/working/peft07-full")
    work.mkdir(exist_ok=False)
    runner = Path("/tmp/peft_job.py")
    runner.write_text(runner_source)
    req = Path("/tmp/peft07-requirements.txt")
    req.write_text(requirements)

    def call(*args):
        timeout = DEADLINE_SECONDS - (time.monotonic() - started)
        if timeout <= 0:
            raise TimeoutError("PEFT full run exceeds the approved deadline")
        subprocess.run([sys.executable, *map(str, args)], check=True, timeout=timeout)

    setup_started = time.monotonic()
    call("-m", "pip", "install", "-q", "-r", req)
    # Kaggle's image ships torchao 0.10.0. PEFT rejects it during LoRA injection,
    # even though neither adapter uses torchao, so remove it before training.
    call("-m", "pip", "uninstall", "-y", "-q", "torchao")
    timings = {"dependency_setup_seconds": time.monotonic() - setup_started,
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "model": MODEL, "revision": REVISION, "deadline_seconds": DEADLINE_SECONDS,
               "train_args": list(map(str, TRAIN_ARGS))}
    try:
        orchestrate(trains[0].parent, tests[0], work, Path("/tmp/peft07-data"),
                    lambda *args: call(runner, *args), expected_manifest, timings,
                    model_args=("--model", MODEL, "--model-revision", REVISION),
                    train_args=TRAIN_ARGS)
    finally:
        timings["worker_seconds"] = time.monotonic() - started
        (work / "timings.json").write_text(json.dumps(timings, indent=2))
