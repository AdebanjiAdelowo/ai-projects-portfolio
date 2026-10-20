"""Offline paired sentiment evaluation on an independently collected test set.

Input CSV columns: id,text,label,baseline_pred[,student_pred]
Labels and predictions must use the same class convention: 0=positive,
1=negative, 2=neutral. Do not reuse Financial PhraseBank samples for an
external evaluation of ProsusAI/finbert. Without a student_pred column the
baseline alone is scored (with a bootstrap CI) and the comparison is not run.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path

LABELS = (0, 1, 2)


def normalize_text(text):
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def fingerprint(text):
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()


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


def paired_labels(rows):
    """Validate rows and return parallel (truth, baseline, student) label lists."""
    rows = list(rows)
    if not rows:
        raise ValueError("Empty test set")
    has_student = all(str(row.get("student_pred", "")).strip() != "" for row in rows)
    ids, fingerprints = set(), set()
    y, base, student = [], [], []
    for row in rows:
        identifier = str(row["id"])
        if not normalize_text(row["text"]) or identifier in ids:
            raise ValueError("Missing text or duplicate example ID")
        digest = fingerprint(row["text"])
        if digest in fingerprints:
            raise ValueError("Duplicate test text")
        ids.add(identifier)
        fingerprints.add(digest)
        keys = ("label", "baseline_pred", "student_pred") if has_student else ("label", "baseline_pred")
        labels = [int(row[key]) for key in keys]
        if any(value not in LABELS for value in labels):
            raise ValueError("Expected class IDs 0, 1 or 2")
        truth, b, s = (*labels, None) if not has_student else labels
        y.append(truth)
        base.append(b)
        student.append(s)
    return y, base, (student if has_student else None)


def evaluate(rows):
    y, base, student = paired_labels(rows)
    if student is None:
        return {"status": "measured_baseline_only", "n": len(y), "baseline": _metrics(y, base),
                "student": "not_run: no student_pred column"}
    base_metrics, student_metrics = _metrics(y, base), _metrics(y, student)
    only_base = sum(b == t != s for t, b, s in zip(y, base, student))
    only_student = sum(s == t != b for t, b, s in zip(y, base, student))
    return {"status": "measured", "n": len(y),
            "baseline": base_metrics, "student": student_metrics,
            "accuracy_delta_student_minus_baseline":
                student_metrics["accuracy"] - base_metrics["accuracy"],
            "macro_f1_delta_student_minus_baseline":
                student_metrics["macro_f1"] - base_metrics["macro_f1"],
            "paired_disagreements": sum(a != b for a, b in zip(base, student)),
            "mcnemar": {"only_baseline_correct": only_base,
                        "only_student_correct": only_student,
                        "exact_two_sided_p": mcnemar_exact_p(only_base, only_student)}}


def mcnemar_exact_p(b, c):
    """Exact two-sided McNemar p-value from the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(y, base, student, n_resamples=2000, seed=0, alpha=0.05):
    """Percentile CIs for student-minus-baseline deltas, resampling examples jointly."""
    rng = random.Random(seed)
    n = len(y)
    deltas = {"accuracy": [], "macro_f1": []}
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y[i] for i in idx]
        bm, sm = _metrics(yt, [base[i] for i in idx]), _metrics(yt, [student[i] for i in idx])
        for key in deltas:
            deltas[key].append(sm[key] - bm[key])

    def interval(values):
        values = sorted(values)
        lo = values[int(math.floor(alpha / 2 * (len(values) - 1)))]
        hi = values[int(math.ceil((1 - alpha / 2) * (len(values) - 1)))]
        return [lo, hi]

    return {"method": "paired_percentile_bootstrap", "n_resamples": n_resamples,
            "seed": seed, "confidence": 1 - alpha,
            "accuracy_delta_ci": interval(deltas["accuracy"]),
            "macro_f1_delta_ci": interval(deltas["macro_f1"])}


def bootstrap_single(y, predictions, n_resamples=2000, seed=0, alpha=0.05):
    """Percentile CIs for one model's accuracy and macro-F1, resampling examples."""
    rng = random.Random(seed)
    n = len(y)
    values = {"accuracy": [], "macro_f1": []}
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        m = _metrics([y[i] for i in idx], [predictions[i] for i in idx])
        for key in values:
            values[key].append(m[key])

    def interval(v):
        v = sorted(v)
        return [v[int(math.floor(alpha / 2 * (len(v) - 1)))], v[int(math.ceil((1 - alpha / 2) * (len(v) - 1)))]]

    return {"method": "percentile_bootstrap", "n_resamples": n_resamples, "seed": seed,
            "accuracy_ci": interval(values["accuracy"]), "macro_f1_ci": interval(values["macro_f1"])}


def check_training_overlap(rows, training_texts):
    """Reject held-out examples whose normalized text appears in training data.

    Exact-after-normalization only: paraphrases and near-duplicates still need
    a separate similarity audit before claiming the test set is uncontaminated.
    """
    training = {fingerprint(text) for text in training_texts if normalize_text(text)}
    overlap = [str(row["id"]) for row in rows if fingerprint(row["text"]) in training]
    if overlap:
        raise ValueError(f"{len(overlap)} held-out texts also occur in training data: "
                         f"{overlap[:10]}")
    return {"training_texts_checked": len(training), "exact_overlap": 0}


def read_training_texts(path):
    """Plain text (one example per line) or CSV with a 'text' or 'sentence' column."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            column = next((c for c in ("text", "sentence") if c in (reader.fieldnames or [])), None)
            if column is None:
                raise ValueError("Training CSV needs a 'text' or 'sentence' column")
            return [row[column] for row in reader]
    return path.read_text(encoding="utf-8").split("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/external_holdout.json"))
    parser.add_argument("--training-texts", type=Path, action="append", default=[],
                        help="Training corpus to check for overlap (repeatable); "
                             ".txt one per line or .csv with a text/sentence column")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="Paired bootstrap resamples for delta CIs (0 disables)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.resolve() in {args.csv.resolve(), *(p.resolve() for p in args.training_texts)}:
        parser.error("Output must not overwrite an input file")
    with args.csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    overlap = None
    if args.training_texts:
        overlap = check_training_overlap(
            rows, [t for p in args.training_texts for t in read_training_texts(p)])
    result = evaluate(rows)
    if args.bootstrap:
        y, base, student = paired_labels(rows)
        result["bootstrap"] = (paired_bootstrap(y, base, student, args.bootstrap, args.seed)
                               if student is not None else
                               {"baseline": bootstrap_single(y, base, args.bootstrap, args.seed)})
    result["training_overlap_check"] = overlap or "not_run"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
