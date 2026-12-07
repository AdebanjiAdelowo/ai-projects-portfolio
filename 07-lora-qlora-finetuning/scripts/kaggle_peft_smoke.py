"""One paired CUDA smoke, using a private mount containing train and validation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
REVISION = "9213176726f574b556790deb65791e0c5aa438b6"


def run(runner_source, requirements, expected_manifest):
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from kaggle_secrets import UserSecretsClient
    import torch

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The smoke requires one visible T4")
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    mounts = list(Path("/kaggle/input").rglob("train.jsonl"))
    if len(mounts) != 1:
        raise RuntimeError("Expected exactly one frozen PEFT train partition")
    data = mounts[0].parent
    if (data / "test.jsonl").exists():
        raise RuntimeError("The test partition must stay sealed")
    for filename in ("train.jsonl", "validation.jsonl"):
        content = (data / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_manifest["files_sha256"][filename]:
            raise RuntimeError(f"Frozen split hash differs: {filename}")
        if content.count(b"\n") != expected_manifest["counts"][filename.removesuffix(".jsonl")]:
            raise RuntimeError(f"Frozen split count differs: {filename}")

    work = Path("/kaggle/working/peft07")
    work.mkdir(exist_ok=False)
    (work / "manifest.json").write_text(json.dumps(expected_manifest, indent=2))
    runner = Path("/tmp/peft_job.py")
    runner.write_text(runner_source)
    req = Path("/tmp/peft07-requirements.txt")
    req.write_text(requirements)

    def invoke(*args):
        timeout = 860 - (time.monotonic() - started)
        if timeout <= 0:
            raise TimeoutError("PEFT smoke exceeds the process deadline")
        subprocess.run([sys.executable, *args], check=True, timeout=timeout)

    setup_started = time.monotonic()
    invoke("-m", "pip", "install", "-q", "-r", req)
    # Kaggle's image ships torchao 0.10.0. PEFT rejects it during LoRA injection,
    # even though neither adapter uses torchao, so remove it before training.
    invoke("-m", "pip", "uninstall", "-y", "-q", "torchao")
    timings = {"dependency_setup_seconds": time.monotonic() - setup_started,
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "model": MODEL, "revision": REVISION}
    for method in ("lora", "qlora"):
        config = ["--method", method, "--model", MODEL, "--model-revision", REVISION,
                  "--data-dir", data]
        output = work / method
        step_start = time.monotonic()
        invoke(runner, "train", *config, "--output-dir", output,
               "--max-steps", "1", "--warmup-steps", "0", "--validation-limit", "2")
        trained = time.monotonic()
        baseline = ["--baseline", work / "lora" / "evaluation.json"] if method == "qlora" else []
        invoke(runner, "evaluate", *config, "--adapter", output / "best",
               "--output", output / "evaluation.json", "--smoke", "--n-samples", "1",
               "--max-new-tokens", "8", *baseline)
        timings[method] = {"train_elapsed_seconds": trained - step_start,
                           "eval_elapsed_seconds": time.monotonic() - trained}
        (work / "timings.json").write_text(json.dumps(timings, indent=2))
    timings["worker_seconds"] = time.monotonic() - started
    (work / "timings.json").write_text(json.dumps(timings, indent=2))
