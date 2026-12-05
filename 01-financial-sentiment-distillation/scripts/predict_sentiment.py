"""Score a sequence-classification sentiment model on an external CSV (CPU or GPU).

Writes id,text,label,baseline_pred[,student_pred] in the project's class
convention (0=positive, 1=negative, 2=neutral) for external_holdout_eval.py,
plus a JSON sidecar with model and data revisions. Inference only: argmax over
logits, no sampling, deterministic.

Built-in label maps:
  twitter-fin   zeroshot/twitter-financial-news-sentiment: 0 Bearish, 1 Bullish,
                2 Neutral -> 1, 0, 2. Bearish/Bullish are market-direction labels,
                close to but not the same as negative/positive sentiment.
  project       labels already use 0=positive, 1=negative, 2=neutral.

Example:
  python scripts/predict_sentiment.py --csv sent_valid.csv --label-map twitter-fin \
      --model ProsusAI/finbert --model-revision 4556d13015211d73dccd3fdd39d39232506f3e43 \
      --output outputs/twitter_valid_finbert.csv
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

LABEL_MAPS = {"twitter-fin": {0: 1, 1: 0, 2: 2}, "project": {0: 0, 1: 1, 2: 2}}
PROJECT_NAMES = {"positive": 0, "negative": 1, "neutral": 2}


def model_to_project(config):
    """Map a model's output indices to project ids via its id2label names."""
    mapping = {}
    for index, name in config.id2label.items():
        key = str(name).lower()
        if key not in PROJECT_NAMES:
            raise ValueError(f"Model label {name!r} is not positive/negative/neutral")
        mapping[int(index)] = PROJECT_NAMES[key]
    if sorted(mapping.values()) != [0, 1, 2]:
        raise ValueError(f"Model labels do not cover all three classes: {config.id2label}")
    return mapping


def predict(model_id, revision, texts, batch_size=32, device=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).to(device).eval()
    mapping = model_to_project(model.config)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                            max_length=128, return_tensors="pt").to(device)
            predictions.extend(mapping[i] for i in model(**enc).logits.argmax(dim=-1).tolist())
    return predictions, {"model": model_id, "revision": revision, "device": device,
                         "label_mapping_model_to_project": mapping}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--label-map", choices=sorted(LABEL_MAPS), required=True)
    parser.add_argument("--model", required=True, help="Baseline (teacher) model")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--student-model", help="Optional distilled student checkpoint")
    parser.add_argument("--student-revision", default="main")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    texts = [r[args.text_column] for r in rows]
    labels = [LABEL_MAPS[args.label_map][int(r[args.label_column])] for r in rows]
    started = time.time()
    baseline, baseline_info = predict(args.model, args.model_revision, texts, args.batch_size)
    student, student_info = (predict(args.student_model, args.student_revision, texts, args.batch_size)
                             if args.student_model else (None, None))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        fields = ["id", "text", "label", "baseline_pred"] + (["student_pred"] if student else [])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, (text, label, b) in enumerate(zip(texts, labels, baseline)):
            row = {"id": f"row{i:05d}", "text": text, "label": label, "baseline_pred": b}
            if student:
                row["student_pred"] = student[i]
            writer.writerow(row)
    sidecar = {"input": str(args.csv.name), "input_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
               "rows": len(rows), "label_map": args.label_map, "baseline": baseline_info,
               "student": student_info, "seconds": round(time.time() - started, 1)}
    args.output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
