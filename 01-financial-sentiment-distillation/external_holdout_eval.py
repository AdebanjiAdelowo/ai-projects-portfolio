"""Offline paired sentiment evaluation on an independently collected test set.

Input CSV columns: id,text,label,baseline_pred,student_pred
Labels and predictions must use the same class convention: 0=positive,
1=negative, 2=neutral. Do not reuse Financial PhraseBank samples for an
external evaluation of ProsusAI/finbert.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

LABELS = (0, 1, 2)


def _metrics(y, predictions):
    n = len(y)
    accuracy = sum(a == b for a, b in zip(y, predictions)) / n
    per_class = {}
    for label in LABELS:
        tp = sum(t == label and p == label for t, p in zip(y, predictions))
        fp = sum(t != label and p == label for t, p in zip(y, predictions))
        fn = sum(t == label and p != label for t, p in zip(y, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_class[str(label)] = {"precision": precision, "recall": recall, "f1": f1,
                                 "support": sum(t == label for t in y)}
    return {"accuracy": accuracy,
            "macro_f1": sum(per_class[str(c)]["f1"] for c in LABELS) / len(LABELS),
            "per_class": per_class}


def evaluate(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty test set")
    ids, fingerprints = set(), set()
    y, base, student = [], [], []
    for row in rows:
        identifier = str(row["id"])
        normalized = " ".join(re.findall(r"\w+", str(row["text"]).casefold()))
        if not normalized or identifier in ids:
            raise ValueError("Missing text or duplicate example ID")
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError("Duplicate test text")
        ids.add(identifier)
        fingerprints.add(fingerprint)
        labels = [int(row[key]) for key in ("label", "baseline_pred", "student_pred")]
        if any(value not in LABELS for value in labels):
            raise ValueError("Expected class IDs 0, 1 or 2")
        truth, b, s = labels
        y.append(truth)
        base.append(b)
        student.append(s)
    return {"status": "measured", "n": len(y),
            "baseline": _metrics(y, base), "student": _metrics(y, student),
            "accuracy_delta_student_minus_baseline":
                _metrics(y, student)["accuracy"] - _metrics(y, base)["accuracy"],
            "paired_disagreements": sum(a != b for a, b in zip(base, student))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/external_holdout.json"))
    args = parser.parse_args()
    with args.csv.open(newline="") as handle:
        result = evaluate(csv.DictReader(handle))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
