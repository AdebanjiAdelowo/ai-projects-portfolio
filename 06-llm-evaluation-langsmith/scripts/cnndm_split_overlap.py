"""Train/test (and validation/test) overlap for CNN/DailyMail 3.0.0, without running a model.

Compares normalized fingerprints (lowercased \\w+ tokens, as in offline_eval.tokens) of
test articles and highlights against the train and validation splits. Besides exact
article matches it reports a cheap near-duplicate signal: articles whose first 60
normalized tokens match (re-published or lightly edited stories). Each category
(exact article, article prefix, shared id, identical reference summary) is reported
separately, for the full test split and for the frozen evaluation sample. Only
counts and test ids are written; no article text.

Data: abisee/cnn_dailymail revision 96df5e686bee6baa90b8bee7c28b81fa3fa6223d. The train
parquets (~772 MB) are read from wherever they already are (e.g. the local Hugging
Face cache); this script never downloads.

Example:
  python scripts/cnndm_split_overlap.py --test test.parquet --validation validation.parquet \
      --train train-00000-of-00003.parquet train-00001-of-00003.parquet train-00002-of-00003.parquet \
      --sample-ids results/cnndm_test_sample_seed0_n500.ids.txt \
      --output results/cnndm_split_overlap_v2.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_eval import tokens  # noqa: E402

PREFIX_TOKENS = 60
# Category -> count key in the full-test report (v1 key names, kept for comparability).
CATEGORIES = {"article_exact": "test_articles_exact",
              "article_first_60_tokens": "test_articles_same_first_60_tokens",
              "id": "test_ids_shared",
              "reference_summary_exact": "test_highlights_exact"}


def fingerprints(text):
    words = tokens(text)
    return (hashlib.sha256(" ".join(words).encode()).hexdigest(),
            hashlib.sha256(" ".join(words[:PREFIX_TOKENS]).encode()).hexdigest())


def split_fingerprints(paths):
    """Sets of article, article-prefix and highlight fingerprints, one parquet at a time."""
    article, prefix, highlight, ids, rows = set(), set(), set(), set(), 0
    for path in paths:
        frame = pd.read_parquet(path, columns=["id", "article", "highlights"])
        for a, p in frame["article"].map(fingerprints):
            article.add(a)
            prefix.add(p)
        highlight.update(frame["highlights"].map(lambda t: fingerprints(t)[0]))
        ids.update(frame["id"])
        rows += len(frame)
        del frame
    return {"article": article, "prefix": prefix, "highlight": highlight, "ids": ids, "rows": rows}


def overlap(test, other):
    """Test ids matching `other`, per category."""
    fp = test["article"].map(fingerprints)
    masks = {"article_exact": fp.map(lambda f: f[0] in other["article"]),
             "article_first_60_tokens": fp.map(lambda f: f[1] in other["prefix"]),
             "id": test["id"].isin(other["ids"]),
             "reference_summary_exact": test["highlights"].map(
                 lambda t: fingerprints(t)[0] in other["highlight"])}
    return {name: test["id"][mask].tolist() for name, mask in masks.items()}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--sample-ids", type=Path, help="frozen evaluation sample, one id per line")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    test = pd.read_parquet(args.test, columns=["id", "article", "highlights"])
    report = {"status": "measured", "dataset": "abisee/cnn_dailymail 3.0.0",
              "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
              "normalization": "lowercase \\w+ tokens; near-duplicate = same first "
                               f"{PREFIX_TOKENS} tokens",
              "sha256": {p.name: sha256(p) for p in [args.test, *args.train,
                                                       *([args.validation] if args.validation else [])]},
              "test_rows": len(test)}
    flagged = {}
    splits = {"train": args.train, **({"validation": [args.validation]} if args.validation else {})}
    for name, paths in splits.items():
        other = split_fingerprints(paths)
        flagged[name] = overlap(test, other)
        report[name] = {"rows": other["rows"],
                        **{CATEGORIES[c]: len(ids) for c, ids in flagged[name].items()}}
    if args.sample_ids:
        sample = args.sample_ids.read_text().split()
        unknown = sorted(set(sample) - set(test["id"]))
        if unknown or len(set(sample)) != len(sample):
            raise ValueError(f"Sample ids repeated or not in the test split: {unknown[:5]}")
        report["sample"] = {"path": str(args.sample_ids), "n": len(sample),
                            "ids_sha256": hashlib.sha256("\n".join(sample).encode()).hexdigest()}
        for name, categories in flagged.items():
            report["sample"][f"vs_{name}"] = {
                c: {"count": len(hits), "ids": hits}
                for c, hits in ((c, sorted(set(sample) & set(ids))) for c, ids in categories.items())}
    report["flagged_test_ids"] = flagged
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "flagged_test_ids"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
