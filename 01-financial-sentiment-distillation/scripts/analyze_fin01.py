"""Statistical analysis of a FIN-01 run from its saved per-example predictions (CPU, stdlib only).

Reads <run-dir>/test_predictions.csv (PhraseBank in-domain test) and
<run-dir>/external_predictions.csv (independent tweets), written by distill.py,
and reports for every model: accuracy and macro-F1 with 95% bootstrap CIs,
per-class precision/recall/F1 and the confusion matrix; and for the distilled
student against the teacher (and against the layer-dropped model without KD):
paired accuracy and macro-F1 differences with paired-bootstrap CIs and an exact
McNemar test. Nothing is fitted or selected here.

Example:
  python scripts/analyze_fin01.py --run-dir outputs/fin01 --output outputs/fin01/analysis.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_holdout_eval import (LABELS, _metrics, bootstrap_single, mcnemar_exact_p,  # noqa: E402
                                   paired_bootstrap)

CLASS_NAMES = {0: "positive", 1: "negative", 2: "neutral"}
COMPARISONS = (("distilled_student", "teacher"), ("distilled_student", "layer_dropped_no_kd"),
               ("layer_dropped_no_kd", "teacher"))


def read_predictions(path):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not {"id", "label"} <= set(columns):
            raise ValueError("Prediction CSV needs unique columns including id and label")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows in {path}")
    models = [c for c in rows[0] if c not in ("id", "text", "label")]
    if not models:
        raise ValueError("Prediction CSV contains no model predictions")
    ids = [r["id"] for r in rows]
    if any(not identifier or not identifier.strip() for identifier in ids) or len(ids) != len(set(ids)):
        raise ValueError("Prediction CSV needs nonempty, unique example IDs")
    labels = [int(r["label"]) for r in rows]
    predictions = {m: [int(r[m]) for r in rows] for m in models}
    for values in (labels, *predictions.values()):
        if not set(values) <= set(LABELS):
            raise ValueError("Unexpected class id")
    return labels, predictions


def confusion(labels, predictions):
    """rows = true class, columns = predicted class, in LABELS order."""
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for t, p in zip(labels, predictions):
        matrix[LABELS.index(t)][LABELS.index(p)] += 1
    return matrix


def analyse_split(labels, predictions, n_resamples, seed):
    if not labels or not predictions or n_resamples < 1:
        raise ValueError("Nonempty labels, model predictions and positive bootstrap count required")
    if any(len(values) != len(labels) for values in predictions.values()):
        raise ValueError("Every model must predict every example")
    out = {"n": len(labels), "class_order": [CLASS_NAMES[c] for c in LABELS],
           "class_support": {CLASS_NAMES[c]: labels.count(c) for c in LABELS}, "models": {}, "paired": {}}
    for name, preds in predictions.items():
        m = _metrics(labels, preds)
        ci = bootstrap_single(labels, preds, n_resamples, seed)
        out["models"][name] = {
            "accuracy": m["accuracy"], "accuracy_ci95": ci["accuracy_ci"],
            "macro_f1": m["macro_f1"], "macro_f1_ci95": ci["macro_f1_ci"],
            "per_class": {CLASS_NAMES[int(k)]: v for k, v in m["per_class"].items()},
            "confusion_matrix_true_rows_pred_cols": confusion(labels, preds)}
    for a, b in COMPARISONS:
        if a not in predictions or b not in predictions:
            continue
        only_b = sum(pb == t != pa for t, pa, pb in zip(labels, predictions[a], predictions[b]))
        only_a = sum(pa == t != pb for t, pa, pb in zip(labels, predictions[a], predictions[b]))
        boot = paired_bootstrap(labels, predictions[b], predictions[a], n_resamples, seed)
        out["paired"][f"{a}_minus_{b}"] = {
            "accuracy_delta": out["models"][a]["accuracy"] - out["models"][b]["accuracy"],
            "accuracy_delta_ci95": boot["accuracy_delta_ci"],
            "macro_f1_delta": out["models"][a]["macro_f1"] - out["models"][b]["macro_f1"],
            "macro_f1_delta_ci95": boot["macro_f1_delta_ci"],
            "mcnemar": {f"only_{b}_correct": only_b, f"only_{a}_correct": only_a,
                        "exact_two_sided_p": mcnemar_exact_p(only_b, only_a)},
            "agreement": sum(x == y for x, y in zip(predictions[a], predictions[b])) / len(labels)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    sources = [args.run_dir / name for name in
               ("test_predictions.csv", "external_predictions.csv", "fin01_report.json")]
    if args.output.resolve() in {p.resolve() for p in sources}:
        parser.error("Output must not overwrite a prediction file or run report")
    if not any(p.exists() for p in sources[:2]):
        parser.error("No prediction files found in --run-dir")
    report = {"run_dir": str(args.run_dir), "bootstrap": {"n_resamples": args.bootstrap, "seed": args.seed,
                                                          "method": "percentile, resampling examples"}}
    for split, filename in (("in_domain_phrasebank_test", "test_predictions.csv"),
                            ("external_twitter_valid", "external_predictions.csv")):
        path = args.run_dir / filename
        if path.exists():
            report[split] = analyse_split(*read_predictions(path), args.bootstrap, args.seed)
    run_report = args.run_dir / "fin01_report.json"
    if run_report.exists():
        r = json.loads(run_report.read_text())
        report["efficiency"] = {name: {k: m.get(k) for k in ("params_M", "layers", "weights_mb",
                                                              "disk_mb_safetensors", "latency")}
                                for name, m in r["models"].items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for split in ("in_domain_phrasebank_test", "external_twitter_valid"):
        if split in report:
            print(split, {m: (round(v["accuracy"], 4), round(v["macro_f1"], 4))
                          for m, v in report[split]["models"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
