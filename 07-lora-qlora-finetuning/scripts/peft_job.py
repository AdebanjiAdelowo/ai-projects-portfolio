"""Unattended, resumable LoRA / QLoRA job with a held-out evaluation (PEFT-07A/B/C).

The notebooks fine-tune on the first 50 rows of fka/awesome-chatgpt-prompts
(now fka/prompts.chat), a prompts-only CSV that is edited continuously, and then
compare models on "I want you to act as a motivational coach.", which is row 15
of the training rows. This script replaces that with:

  prepare   (CPU)  pin a dataset revision, deduplicate prompts, and write
                   prompt-disjoint train/validation/test JSONL plus a manifest.
  preflight (any)  check accelerator, VRAM, disk, packages and credentials.
  train     (GPU)  LoRA or QLoRA on one base model with identical data, steps and
                   seed, so the two are directly comparable (PEFT-07C). Periodic
                   checkpoints, automatic resume, best step chosen on validation
                   loss only.
  evaluate  (GPU)  held-out per-token negative log-likelihood of the adapter vs
                   the same base with the adapter disabled (paired bootstrap CI),
                   plus greedy generations for qualitative review.

The dataset has no reference responses, so the honest held-out metric is how
well each model predicts unseen prompts of this style (NLL / perplexity). It is
not instruction-following quality. Every step writes JSON with versions, hashes
and seeds. `--tiny-random-model` runs the whole train/evaluate path on CPU with a
randomly initialised 2-layer Llama (no weights downloaded) as a smoke test.

Examples:
  python scripts/peft_job.py prepare --csv prompts.csv --revision <sha> --output-dir data/splits
  python scripts/peft_job.py preflight --method qlora --min-vram-gb 10 --output outputs/preflight.json
  python scripts/peft_job.py train --method lora --model meta-llama/Llama-3.2-1B-Instruct \
      --model-revision <sha> --data-dir data/splits --output-dir outputs/lora_1b --max-steps 300
  python scripts/peft_job.py evaluate --method lora --model meta-llama/Llama-3.2-1B-Instruct \
      --model-revision <sha> --data-dir data/splits --adapter outputs/lora_1b/best \
      --output outputs/lora_1b/heldout_eval.json
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
from pathlib import Path

NOTEBOOK_EVAL_PROMPT = "I want you to act as a motivational coach."
TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n"


# ---------------------------------------------------------------------------
# Data preparation (CPU, standard library only)
# ---------------------------------------------------------------------------

def normalize(text):
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def fingerprint(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_prompts(rows, seed=42, val_fraction=0.1, test_fraction=0.2):
    """Deduplicate by normalized prompt, then assign whole groups to one split."""
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("Invalid validation/test fractions")
    groups = {}
    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        if not normalize(prompt):
            continue
        groups.setdefault(fingerprint(prompt), []).append(row)
    if len(groups) < 3:
        raise ValueError("Need at least three distinct prompts")
    order = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())
    n_test = max(1, round(len(order) * test_fraction))
    n_val = max(1, round(len(order) * val_fraction))
    if n_test + n_val >= len(order):
        raise ValueError("Too few prompts for three splits")
    splits = {"test": order[:n_test], "validation": order[n_test:n_test + n_val],
              "train": order[n_test + n_val:]}
    out = {}
    for name, keys in splits.items():
        out[name] = []
        for key in sorted(keys):
            # Keep one copy per duplicated prompt, chosen independently of CSV row order.
            first = min(groups[key], key=lambda r: (r["prompt"].strip(), r.get("act", "")))
            out[name].append({"id": key[:16], "act": first.get("act", ""),
                              "prompt": first["prompt"].strip(),
                              "duplicates_dropped": len(groups[key]) - 1})
    assert_disjoint(out)
    return out


def assert_disjoint(splits):
    seen = {}
    for name, rows in splits.items():
        for row in rows:
            key = fingerprint(row["prompt"])
            if key in seen and seen[key] != name:
                raise ValueError(f"Prompt in both {seen[key]} and {name}: {row['prompt'][:60]!r}")
            seen[key] = name


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n")
            if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")


def load_splits(data_dir, names=("train", "validation", "test")):
    splits = {name: read_jsonl(Path(data_dir) / f"{name}.jsonl")
              for name in names}
    assert_disjoint(splits)
    return splits


def cmd_prepare(args):
    csv.field_size_limit(2**31 - 1)  # some community prompts exceed the 128 KB default
    with open(args.csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    splits = split_prompts(rows, args.seed, args.validation_fraction, args.test_fraction)
    out = Path(args.output_dir)
    for name, part in splits.items():
        write_jsonl(out / f"{name}.jsonl", part)
    needle = normalize(NOTEBOOK_EVAL_PROMPT)
    located = next((name for name, part in splits.items()
                    if any(needle in normalize(r["prompt"]) for r in part)), None)
    manifest = {
        "source": {"dataset": "fka/prompts.chat (formerly fka/awesome-chatgpt-prompts)",
                   "revision": args.revision, "file": Path(args.csv).name,
                   "sha256": sha256_file(args.csv), "license": "CC0-1.0 (dataset card)",
                   "rows": len(rows)},
        "seed": args.seed, "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "counts": {name: len(part) for name, part in splits.items()},
        "duplicates_dropped": sum(r["duplicates_dropped"] for p in splits.values() for r in p),
        "files_sha256": {f"{name}.jsonl": sha256_file(out / f"{name}.jsonl") for name in splits},
        "notebook_eval_prompt_split": located,
        "note": "Only the test split is for final reporting; choose checkpoints on validation.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Statistics (standard library only)
# ---------------------------------------------------------------------------

def paired_bootstrap_mean_diff(a, b, n_resamples=2000, seed=0):
    """CI for mean(a - b) over paired examples."""
    if len(a) != len(b) or not a:
        raise ValueError("Paired lists must be equal-length and non-empty")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return {"mean": sum(diffs) / n,
            "ci95": [means[int(0.025 * (n_resamples - 1))], means[int(0.975 * (n_resamples - 1)) + 1]],
            "fraction_improved": sum(d < 0 for d in diffs) / n}


def token_weighted(nll_sums, token_counts):
    tokens = sum(token_counts)
    mean = sum(nll_sums) / tokens
    return {"mean_token_nll": mean, "perplexity": math.exp(mean), "tokens": tokens}


# ---------------------------------------------------------------------------
# Environment checks
# ---------------------------------------------------------------------------

def environment(method=None):
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hf_token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
            "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1)}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            module = __import__(package)
            info[package] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001 - report any import failure
            info[package] = f"unavailable: {type(exc).__name__}"
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["vram_gb"] = round(props.total_memory / 1e9, 1)
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        info["cuda_available"] = False
    return info


def cmd_preflight(args):
    info = environment(args.method)
    problems = []
    if not info.get("cuda_available"):
        problems.append("No CUDA GPU visible (training and QLoRA need one; do not train on a laptop)")
    if info.get("cuda_available") and info.get("vram_gb", 0) < args.min_vram_gb:
        problems.append(f"GPU has {info['vram_gb']} GB; job expects >= {args.min_vram_gb} GB")
    if args.method == "qlora" and str(info.get("bitsandbytes", "")).startswith("unavailable"):
        problems.append("bitsandbytes is required for QLoRA (CUDA only)")
    for package in ("torch", "transformers", "peft"):
        if str(info.get(package, "")).startswith("unavailable"):
            problems.append(f"{package} is not installed")
    if args.gated and not info["hf_token_present"]:
        problems.append("Gated model: set HF_TOKEN from the platform's secret store (never in code)")
    if info["disk_free_gb"] < args.min_disk_gb:
        problems.append(f"Only {info['disk_free_gb']} GB disk free; need >= {args.min_disk_gb} GB")
    if args.data_dir:
        try:
            counts = {k: len(v) for k, v in load_splits(args.data_dir).items()}
            info["data_counts"] = counts
        except (OSError, ValueError) as exc:
            problems.append(f"Data splits invalid: {exc}")
    report = {"ok": not problems, "problems": problems, "environment": info}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not problems else 2


# ---------------------------------------------------------------------------
# Model code (imports torch lazily)
# ---------------------------------------------------------------------------

def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_model(args, for_training):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.tiny_random_model:
        from transformers import LlamaConfig, LlamaForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                                                  local_files_only=True)
        config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=512)
        torch.manual_seed(0)
        model = LlamaForCausalLM(config)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
        kwargs = {"revision": args.model_revision}
        # T4/P100 (Colab free tier, Kaggle) lack native bf16: fall back to fp32 weights for
        # LoRA and fp16 compute for QLoRA there. Recorded in the run manifest's environment.
        # is_bf16_supported() reports True on T4 (emulated); require compute capability >= 8.0.
        bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        if args.method == "qlora":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch.bfloat16 if bf16 else torch.float32
            if torch.cuda.is_available():
                kwargs["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        if args.method == "qlora":
            from bitsandbytes.nn import Linear4bit

            layers = [module for module in model.modules() if isinstance(module, Linear4bit)]
            if not layers or any(layer.weight.quant_type != "nf4" or layer.weight.quant_state is None
                                 for layer in layers):
                raise RuntimeError("Expected initialized NF4 linear layers")
            print(json.dumps({"quantization": "nf4", "initialized_linear4bit_layers": len(layers)}),
                  flush=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = not for_training
    return model, tokenizer


def device_of(model):
    return next(model.parameters()).device


def batches(texts, tokenizer, batch_size, max_length, shuffle_seed=None):
    order = list(range(len(texts)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [texts[i] for i in order[start:start + batch_size]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        yield enc


def per_example_nll(model, tokenizer, texts, max_length, batch_size=8):
    """Summed next-token NLL and token count for each text."""
    import torch
    sums, counts = [], []
    model.eval()
    with torch.no_grad():
        for enc in batches(texts, tokenizer, batch_size, max_length):
            enc = {k: v.to(device_of(model)) for k, v in enc.items()}
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            shift_logits, shift_labels = logits[:, :-1].float(), enc["labels"][:, 1:]
            loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                ignore_index=-100, reduction="none").view(shift_labels.shape)
            mask = shift_labels != -100
            sums.extend((loss * mask).sum(dim=1).tolist())
            counts.extend(mask.sum(dim=1).tolist())
    return sums, counts


def lora_config(args):
    from peft import LoraConfig
    return LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM")


def latest_checkpoint(output_dir):
    checkpoints = sorted(Path(output_dir).glob("checkpoint-*"),
                         key=lambda p: int(p.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def cmd_train(args):
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
    from transformers import get_cosine_schedule_with_warmup

    seed_everything(args.seed)
    splits = load_splits(args.data_dir, ("train", "validation"))
    train_texts = [TEMPLATE.format(prompt=r["prompt"]) for r in splits["train"]]
    val_texts = [TEMPLATE.format(prompt=r["prompt"]) for r in splits["validation"][:args.validation_limit]]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args, for_training=True)
    if args.method == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.tiny_random_model or not torch.cuda.is_available():
        model = model.to("cpu")
    model = get_peft_model(model, lora_config(args))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)

    step, history, best = 0, [], {"step": None, "val_loss": float("inf")}
    resume = latest_checkpoint(out)
    if resume is not None:  # recover after a preempted session
        from safetensors.torch import load_file
        state = torch.load(resume / "trainer_state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(resume / "adapter_model.safetensors"))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, history, best = state["step"], state["history"], state["best"]
        print(f"Resumed from {resume} at step {step}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = step_started = time.perf_counter()
    step_seconds = []
    step_losses = []
    accumulated_loss = 0.0
    # An optimizer step consumes grad_accum micro-batches; a trailing partial group
    # at the end of an epoch is dropped. On resume, skip what was already consumed
    # so the data order matches an uninterrupted run exactly.
    steps_per_epoch = math.ceil(len(train_texts) / args.batch_size) // args.grad_accum
    if steps_per_epoch < 1:
        raise ValueError("Fewer micro-batches than --grad-accum; lower it or add data")
    epoch, done_in_epoch = divmod(step, steps_per_epoch)
    model.train()
    while step < args.max_steps:
        micro = 0
        for index, enc in enumerate(batches(train_texts, tokenizer, args.batch_size,
                                            args.max_length, shuffle_seed=args.seed + epoch)):
            if index < done_in_epoch * args.grad_accum:
                continue
            if index >= steps_per_epoch * args.grad_accum:
                break
            enc = {k: v.to(device_of(model)) for k, v in enc.items()}
            loss = model(**enc).loss / args.grad_accum
            scalar_loss = loss.detach().item()
            if not math.isfinite(scalar_loss):
                raise ValueError(f"Non-finite {args.method} training loss at optimizer step {step + 1}")
            loss.backward()
            accumulated_loss += scalar_loss
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_seconds.append(time.perf_counter() - step_started)
            step_losses.append({"step": step, "train_loss": accumulated_loss})
            accumulated_loss = 0.0
            if step % args.eval_every == 0 or step == args.max_steps:
                sums, counts = per_example_nll(model, tokenizer, val_texts, args.max_length)
                val_loss = sum(sums) / sum(counts)
                if not math.isfinite(val_loss):
                    raise ValueError(f"Non-finite {args.method} validation loss at optimizer step {step}")
                history.append({"step": step, "train_loss": step_losses[-1]["train_loss"],
                                "val_loss": val_loss, "lr": scheduler.get_last_lr()[0]})
                print(json.dumps(history[-1]))
                ckpt = out / f"checkpoint-{step}"
                model.save_pretrained(ckpt)
                if val_loss < best["val_loss"]:
                    best = {"step": step, "val_loss": val_loss}
                    if (out / "best").exists():
                        shutil.rmtree(out / "best")
                    shutil.copytree(ckpt, out / "best")
                torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            "step": step, "history": history, "best": best}, ckpt / "trainer_state.pt")
                for old in sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))[:-args.keep_checkpoints]:
                    shutil.rmtree(old)
                model.train()
            step_started = time.perf_counter()
            if step >= args.max_steps:
                break
        epoch += 1
        done_in_epoch = 0

    manifest = {
        "job": f"PEFT-07-{args.method}", "status": "completed", "method": args.method,
        "model": "tiny-random-llama (smoke test)" if args.tiny_random_model else args.model,
        "model_revision": args.model_revision, "seed": args.seed,
        "data_manifest": json.loads((Path(args.data_dir) / "manifest.json").read_text())
        if (Path(args.data_dir) / "manifest.json").exists() else None,
        "hyperparameters": {k: getattr(args, k) for k in (
            "max_steps", "lr", "warmup_steps", "batch_size", "grad_accum", "max_length",
            "lora_r", "lora_alpha", "lora_dropout", "target_modules", "eval_every")},
        "trainable_parameters": trainable, "total_parameters": total,
        "best": best, "history": history, "train_seconds_this_session": round(time.perf_counter() - started, 3),
        "optimizer_step_seconds_this_session": step_seconds,
        "optimizer_step_losses_this_session": step_losses,
        "validation_examples": len(val_texts),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "environment": environment(args.method),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("job", "best", "trainable_parameters", "peak_vram_gb")}))


def cmd_evaluate(args):
    import torch
    from peft import PeftModel
    seed_everything(args.seed)
    split = "validation" if args.smoke else "test"
    names = ("train", "validation") if args.smoke else ("train", "validation", "test")
    test = load_splits(args.data_dir, names)[split][:2 if args.smoke else None]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    texts = [TEMPLATE.format(prompt=r["prompt"]) for r in test]
    model, tokenizer = load_model(args, for_training=False)
    if args.tiny_random_model or not torch.cuda.is_available():
        model = model.to("cpu")
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    adapter_sums, counts = per_example_nll(model, tokenizer, texts, args.max_length)
    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    ids = [row["id"] for row in test]
    if baseline:
        if (baseline["example_ids"], baseline["model_revision"], baseline["model"],
            baseline["split"], baseline["max_length"]) != (
                ids, args.model_revision, args.model, split, args.max_length
            ):
            raise ValueError("Frozen baseline evaluation settings or example IDs differ")
        base_sums, base_counts = baseline["base_nll_sums"], baseline["token_counts"]
    else:
        with model.disable_adapter():
            base_sums, base_counts = per_example_nll(model, tokenizer, texts, args.max_length)
    if counts != base_counts:
        raise AssertionError("Token counts differ between base and adapter")
    per_token = lambda sums: [s / c for s, c in zip(sums, counts)]  # noqa: E731
    samples = []
    for row in test[:args.n_samples]:
        prompt = TEMPLATE.format(prompt=row["prompt"])
        enc = tokenizer(prompt, return_tensors="pt").to(device_of(model))
        variants = [("adapter", None)]
        if baseline is None:
            variants.append(("base", model.disable_adapter))
        for label, ctx in variants:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            generation_started = time.perf_counter()
            with (ctx() if ctx else _null()):
                generated = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                           pad_token_id=tokenizer.pad_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            samples.append({"id": row["id"], "model": label,
                            "generation_seconds": time.perf_counter() - generation_started,
                            "generated_tokens": generated.shape[1] - enc["input_ids"].shape[1],
                            "text": tokenizer.decode(
                generated[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)})
    report = {
        "job": f"PEFT-07-{args.method}-eval", "status": "smoke" if args.smoke else "measured", "split": split,
        "model": args.model, "model_revision": args.model_revision, "example_ids": ids,
        "max_length": args.max_length, "base_nll_sums": base_sums,
        "adapter_nll_sums": adapter_sums, "token_counts": counts,
        "baseline_report": args.baseline,
        "evaluation_seconds": time.perf_counter() - started,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        "n_examples": len(texts), "metric": "held-out next-token NLL on unseen prompts (lower is better)",
        "adapter": token_weighted(adapter_sums, counts), "base": token_weighted(base_sums, counts),
        "per_example_token_nll_diff_adapter_minus_base":
            paired_bootstrap_mean_diff(per_token(adapter_sums), per_token(base_sums)),
        "adapter_path": str(args.adapter), "seed": args.seed, "greedy_samples": samples,
        "caveat": "Measures fit to the prompt style, not instruction-following or helpfulness.",
        "environment": environment(args.method),
    }
    if baseline:
        report["per_example_token_nll_diff_adapter_minus_lora"] = paired_bootstrap_mean_diff(
            per_token(adapter_sums), per_token(baseline["adapter_nll_sums"]))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("n_examples", "adapter", "base",
                                             "per_example_token_nll_diff_adapter_minus_base")}, indent=2))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def add_model_args(parser):
    parser.add_argument("--method", choices=("lora", "qlora"), required=True)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--model-revision", default="main",
                        help="Pin a commit sha for reproducibility")
    parser.add_argument("--tiny-random-model", action="store_true",
                        help="CPU smoke test with a random 2-layer Llama (no weights downloaded)")
    parser.add_argument("--tokenizer", help="Local tokenizer for --tiny-random-model")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=256)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--csv", required=True)
    prep.add_argument("--revision", required=True, help="Dataset commit sha the CSV came from")
    prep.add_argument("--output-dir", default="data/splits")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--validation-fraction", type=float, default=0.1)
    prep.add_argument("--test-fraction", type=float, default=0.2)
    pre = sub.add_parser("preflight")
    pre.add_argument("--method", choices=("lora", "qlora"), default="lora")
    pre.add_argument("--min-vram-gb", type=float, default=14)
    pre.add_argument("--min-disk-gb", type=float, default=20)
    pre.add_argument("--gated", action="store_true", help="Model needs a Hugging Face token")
    pre.add_argument("--data-dir")
    pre.add_argument("--output")
    train = sub.add_parser("train")
    add_model_args(train)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--max-steps", type=int, default=300)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--warmup-steps", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--grad-accum", type=int, default=4)
    train.add_argument("--eval-every", type=int, default=50)
    train.add_argument("--validation-limit", type=int)
    train.add_argument("--keep-checkpoints", type=int, default=2)
    train.add_argument("--lora-r", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--target-modules", nargs="+",
                       default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    ev = sub.add_parser("evaluate")
    add_model_args(ev)
    ev.add_argument("--adapter", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--smoke", action="store_true", help="Evaluate only two validation examples")
    ev.add_argument("--baseline", help="Reuse the unquantized frozen base from the LoRA evaluation")
    ev.add_argument("--n-samples", type=int, default=5)
    ev.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args(argv)
    return {"prepare": cmd_prepare, "preflight": cmd_preflight, "train": cmd_train,
            "evaluate": cmd_evaluate}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
