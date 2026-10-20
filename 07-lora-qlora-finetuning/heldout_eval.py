"""Frozen prompt splits and deterministic offline adapter evaluation.

Input JSONL: {"id": "...", "prompt": "...", "reference": "...",
              "predictions": {"base": "...", "lora": "...", "qlora": "..."}}.
Metrics are lexical diagnostics, NOT measures of instruction-following quality.
Do not tune on the test split; do not present these as task success rates.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def split_examples(examples, test_fraction=0.2, seed=42):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    by_prompt = {}
    ids = set()
    for example in examples:
        identifier = str(example["id"])
        prompt = normalize(example["prompt"])
        if not prompt or not normalize(example["reference"]):
            raise ValueError("Prompt and reference must be nonempty")
        if identifier in ids:
            raise ValueError(f"Duplicate example ID: {identifier}")
        ids.add(identifier)
        key = hashlib.sha256(prompt.encode()).hexdigest()
        by_prompt.setdefault(key, []).append(example)
    keys = sorted(by_prompt)
    if len(keys) < 2:
        raise ValueError("Need at least two distinct prompt groups")
    random.Random(seed).shuffle(keys)
    n_test = max(1, min(len(keys) - 1, round(len(keys) * test_fraction)))
    heldout = set(keys[:n_test])
    train, test = [], []
    for key in keys:
        (test if key in heldout else train).extend(by_prompt[key])
    return train, test


def assert_no_train_overlap(train, test):
    """Reject held-out examples whose normalized prompt also appears in training data."""
    seen = {hashlib.sha256(normalize(x["prompt"]).encode()).hexdigest() for x in train}
    leaked = [str(x["id"]) for x in test
              if hashlib.sha256(normalize(x["prompt"]).encode()).hexdigest() in seen]
    if leaked:
        raise ValueError(f"{len(leaked)} held-out prompts also occur in training data: {leaked[:10]}")


def token_f1(prediction, reference):
    from collections import Counter
    a, b = Counter(normalize(prediction).split()), Counter(normalize(reference).split())
    common = sum((a & b).values())
    return 2 * common / (sum(a.values()) + sum(b.values())) if (a or b) else 0.0


def evaluate(examples, model_names=("base", "lora", "qlora")):
    examples = list(examples)
    if not examples:
        raise ValueError("No held-out predictions supplied")
    scores = {model: [] for model in model_names}
    for example in examples:
        predictions = example.get("predictions", {})
        for model in model_names:
            if model not in predictions or not isinstance(predictions[model], str):
                raise ValueError(f"Missing text prediction for {model} on {example['id']}")
            scores[model].append(token_f1(predictions[model], example["reference"]))
    return {"status": "measured", "n_examples": len(examples),
            "metric": "reference_token_f1_not_task_success",
            "scores": {name: sum(values) / len(values) for name, values in scores.items()}}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                          encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split")
    split.add_argument("--input", required=True)
    split.add_argument("--output-dir", default="data/splits")
    split.add_argument("--seed", type=int, default=42)
    score = sub.add_parser("score")
    score.add_argument("--input", required=True)
    score.add_argument("--output", default="outputs/heldout_metrics.json")
    score.add_argument("--models", nargs="+", default=["base", "lora", "qlora"])
    score.add_argument("--train", help="Training JSONL; held-out prompts found in it are rejected")
    args = parser.parse_args()
    if args.command == "split":
        train, test = split_examples(read_jsonl(args.input), seed=args.seed)
        write_jsonl(Path(args.output_dir) / "train.jsonl", train)
        write_jsonl(Path(args.output_dir) / "test.jsonl", test)
        print(json.dumps({"train": len(train), "test": len(test), "seed": args.seed}))
    else:
        examples = read_jsonl(args.input)
        if args.train:
            assert_no_train_overlap(read_jsonl(args.train), examples)
        result = evaluate(examples, args.models)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
