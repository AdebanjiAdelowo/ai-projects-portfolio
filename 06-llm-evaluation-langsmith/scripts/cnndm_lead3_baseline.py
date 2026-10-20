"""Lead-3 on the CNN/DailyMail test split, with integrity checks and two ROUGE implementations.

Needs pandas + pyarrow to read the parquet files; rouge-score (Google's reference
package, `pip install rouge-score==0.1.2`) is optional but required for numbers
comparable to the literature (stemming, rougeLsum). No model is run.

Data: abisee/cnn_dailymail config 3.0.0 on Hugging Face, pinned revision
96df5e686bee6baa90b8bee7c28b81fa3fa6223d (test parquet SHA-256 04e322d2...,
validation 65a5ccce...). Download, e.g.:
  curl -L -o test.parquet https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/<rev>/3.0.0/test-00000-of-00001.parquet

Example:
  python scripts/cnndm_lead3_baseline.py --test test.parquet --validation validation.parquet \
      --output results/cnndm_lead3_test_v1.json
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_eval import rouge_l_f1, rouge_n_f1, tokens  # noqa: E402


def fingerprint(text):
    return hashlib.sha256(" ".join(tokens(text)).encode()).hexdigest()


def lead3_sentences(article):
    """Same split as offline_eval.lead3, kept as a list for rougeLsum."""
    return [s for s in re.split(r"(?<=[.!?])\s+", article.strip())[:3] if s]


def bootstrap(values, n_resamples, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [means[int(0.025 * (n_resamples - 1))], means[int(0.975 * (n_resamples - 1)) + 1]]


def integrity(test, validation=None):
    article_fp = test["article"].map(fingerprint)
    report = {
        "test_rows": len(test),
        "duplicate_ids": int(test["id"].duplicated().sum()),
        "duplicate_articles_normalized": int(article_fp.duplicated().sum()),
        "duplicate_highlights_normalized": int(test["highlights"].map(fingerprint).duplicated().sum()),
        "empty_articles": int((test["article"].str.strip() == "").sum()),
    }
    if validation is not None:
        val_fp = set(validation["article"].map(fingerprint))
        report["validation_rows"] = len(validation)
        report["test_articles_also_in_validation"] = int(article_fp.isin(val_fp).sum())
        report["test_ids_also_in_validation"] = int(test["id"].isin(set(validation["id"])).sum())
    report["train_overlap"] = "not_checked: the train split (772 MB) was not downloaded"
    return report


def score(test, n_resamples):
    ours = {"rouge1_f1": [], "rouge2_f1": [], "rougeL_f1": []}
    for article, reference in zip(test["article"], test["highlights"]):
        prediction = " ".join(lead3_sentences(article))
        ours["rouge1_f1"].append(rouge_n_f1(prediction, reference, 1))
        ours["rouge2_f1"].append(rouge_n_f1(prediction, reference, 2))
        ours["rougeL_f1"].append(rouge_l_f1(prediction, reference))
    result = {"offline_eval_no_stemming": {
        k: {"mean": sum(v) / len(v), "bootstrap_95ci": bootstrap(v, n_resamples)}
        for k, v in ours.items()}}
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        result["rouge_score_reference"] = "not_run: rouge-score not installed"
        return result, ours
    official = {}
    for stem in (False, True):
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=stem)
        values = {k: [] for k in ("rouge1", "rouge2", "rougeL", "rougeLsum")}
        for article, reference in zip(test["article"], test["highlights"]):
            scores = scorer.score("\n".join(s.strip() for s in reference.split("\n") if s.strip()),
                                  "\n".join(lead3_sentences(article)))
            for key in values:
                values[key].append(scores[key].fmeasure)
        official["stemmed" if stem else "no_stemming"] = {
            k: {"mean": sum(v) / len(v), "bootstrap_95ci": bootstrap(v, n_resamples)}
            for k, v in values.items()}
        if not stem:
            official["max_abs_diff_vs_offline_eval_no_stemming"] = {
                "rouge1": max(abs(a - b) for a, b in zip(values["rouge1"], ours["rouge1_f1"])),
                "rouge2": max(abs(a - b) for a, b in zip(values["rouge2"], ours["rouge2_f1"])),
                "rougeL": max(abs(a - b) for a, b in zip(values["rougeL"], ours["rougeL_f1"])),
            }
            official["mean_abs_diff_vs_offline_eval_no_stemming"] = {
                key: sum(abs(a - b) for a, b in zip(values[key], ours[mine])) / len(test)
                for key, mine in (("rouge1", "rouge1_f1"), ("rouge2", "rouge2_f1"),
                                  ("rougeL", "rougeL_f1"))}
    import rouge_score
    result["rouge_score_reference"] = {"package_version": getattr(rouge_score, "__version__", "0.1.2"),
                                       **official}
    return result, ours


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    test = pd.read_parquet(args.test)
    validation = pd.read_parquet(args.validation) if args.validation else None
    checks = integrity(test, validation)
    scores, _ = score(test, args.bootstrap)
    report = {
        "status": "measured", "system": "lead3", "split": "test",
        "dataset": {"name": "abisee/cnn_dailymail", "config": "3.0.0",
                    "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
                    "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
                    "license_note": "HF card lists apache-2.0; article text remains CNN/Daily Mail "
                                    "copyright. Research use; do not redistribute articles."},
        "integrity": checks, "scores": scores,
        "duplicates_retained": "Duplicates are reported, not removed, so the score is comparable "
                               "to the standard 11,490-article test set.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"integrity": checks, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
