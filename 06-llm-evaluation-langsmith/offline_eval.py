"""Reproducible summarization baselines and offline held-out evaluation.

Input JSONL rows: {"id": str, "article": str, "reference": str,
                   "predictions": {"model_name": "summary"}}.
No API requests or GPU inference occur in this script. Predictions must be
generated separately on a frozen, article-disjoint test set.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path


def tokens(text):
    return re.findall(r"\w+", text.lower())


def lead3(article):
    """First three sentence-like spans, a strong extractive news baseline."""
    sentences = re.split(r"(?<=[.!?])\s+", article.strip())
    return " ".join(s for s in sentences[:3] if s)


def ngram_counts(text, n):
    t = tokens(text)
    return Counter(tuple(t[i:i+n]) for i in range(len(t)-n+1))


def rouge_n_f1(prediction, reference, n=1):
    pred, ref = ngram_counts(prediction, n), ngram_counts(reference, n)
    overlap = sum((pred & ref).values())
    p_total, r_total = sum(pred.values()), sum(ref.values())
    return (2 * overlap / (p_total + r_total)) if (p_total + r_total) else 0.0


def lcs_length(a, b):
    prev = [0] * (len(b) + 1)
    for item in a:
        curr = [0]
        for j, other in enumerate(b, start=1):
            curr.append(prev[j-1] + 1 if item == other else max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_f1(prediction, reference):
    p, r = tokens(prediction), tokens(reference)
    return 2 * lcs_length(p, r) / (len(p) + len(r)) if (len(p) + len(r)) else 0.0


def evaluate(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No evaluation examples")
    ids, hashes = set(), set()
    per_model = {}
    for row in rows:
        identifier = row["id"]
        article = row["article"]
        reference = row["reference"]
        if identifier in ids:
            raise ValueError(f"Duplicate example ID: {identifier}")
        digest = hashlib.sha256(" ".join(tokens(article)).encode()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate article content: {identifier}")
        ids.add(identifier)
        hashes.add(digest)
        predictions = {"lead3": lead3(article), **row.get("predictions", {})}
        if "lead3" in row.get("predictions", {}):
            raise ValueError("lead3 is a reserved baseline name")
        for model, prediction in predictions.items():
            if not isinstance(prediction, str):
                raise ValueError(f"Non-text prediction for {model}")
            per_model.setdefault(model, []).append({
                "id": identifier,
                "rouge1_f1": rouge_n_f1(prediction, reference, 1),
                "rouge2_f1": rouge_n_f1(prediction, reference, 2),
                "rougeL_f1": rouge_l_f1(prediction, reference),
            })
    if any(len(records) != len(rows) for records in per_model.values()):
        raise ValueError("Every model must have predictions for every article")
    return {"status": "measured", "n_articles": len(rows),
            "results": {model: {
                "mean_" + key: sum(r[key] for r in records) / len(records)
                for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1")}
                for model, records in per_model.items()},
            "per_article": per_model}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/offline_metrics.json"))
    parser.add_argument("--tuning-input", type=Path, help="Optional tuning JSONL to check article overlap")
    args = parser.parse_args()
    inputs = {args.input.resolve()}
    if args.tuning_input:
        inputs.add(args.tuning_input.resolve())
    if args.output.resolve() in inputs:
        parser.error("Output must not overwrite input data")
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.tuning_input:
        tuning = [json.loads(line) for line in args.tuning_input.read_text(encoding="utf-8").splitlines() if line.strip()]
        def fingerprints(examples):
            return {hashlib.sha256(" ".join(tokens(x["article"])).encode()).hexdigest() for x in examples}
        if fingerprints(rows) & fingerprints(tuning):
            raise ValueError("Article leakage between tuning and held-out evaluation")
    result = evaluate(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
