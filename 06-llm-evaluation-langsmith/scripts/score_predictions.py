"""Score summarization predictions with reference ROUGE and paired uncertainty vs Lead-3.

Input: JSONL from generate_summaries.py ({id, article, reference, predictions}).
Uses Google's rouge-score (stemmed ROUGE-1/2/Lsum, the CNN/DM convention) and
adds Lead-3 computed from each article. For every model it reports the mean
with a 95% bootstrap CI and the paired difference to Lead-3 (resampling
articles jointly), so "beats Lead-3" is a claim with an interval.

Duplicate row ids are always rejected. With --ids (the frozen sample, optionally
its first --limit entries) the rows must cover exactly those ids, no more and no
fewer, and the report records the coverage check.

--per-article writes one record per article (frozen order when --ids is given) with each
system's ROUGE F-measures, summary word counts and the generator's per-article metadata,
but no article, reference or generated text, so it can be committed. It is created
exclusively and never overwrites an existing file.

Example:
  pip install rouge-score==0.1.2
  python scripts/score_predictions.py --input outputs/cnndm_test500_predictions.jsonl \
      --ids results/cnndm_test_sample_seed0_n500.ids.txt --output results/cnndm_test500_scores.json
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnndm_lead3_baseline import lead3_sentences  # noqa: E402

METRICS = ("rouge1", "rouge2", "rougeLsum")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def bootstrap_mean(values, n_resamples, seed):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [means[int(0.025 * (n_resamples - 1))], means[int(0.975 * (n_resamples - 1)) + 1]]


def sentences(text):
    return "\n".join(s.strip() for s in text.split("\n") if s.strip())


def check_coverage(rows, ids):
    """Rows must cover the frozen ids exactly once each; returns the coverage record."""
    found = [r["id"] for r in rows]
    duplicated = sorted(i for i, count in Counter(found).items() if count > 1)
    if duplicated:
        raise ValueError(f"Duplicate prediction ids: {duplicated[:5]}")
    if ids is None:
        return {"checked_against_frozen_ids": False, "n_rows": len(found)}
    if len(set(ids)) != len(ids):
        raise ValueError("The frozen id list itself contains duplicates")
    found_set = set(found)
    missing, unexpected = [i for i in ids if i not in found_set], sorted(set(found) - set(ids))
    if missing or unexpected:
        raise ValueError(f"Coverage mismatch: {len(missing)} frozen ids missing (e.g. {missing[:3]}), "
                         f"{len(unexpected)} unexpected ids (e.g. {unexpected[:3]})")
    return {"checked_against_frozen_ids": True, "n_rows": len(found), "n_expected": len(ids),
            "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


def score(rows, n_resamples=1000, seed=0, status="measured", ids=None, per_article=None):
    from rouge_score import rouge_scorer
    coverage = check_coverage(rows, ids)
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    models = sorted({m for r in rows for m in r.get("predictions", {})})
    if "lead3" in models:
        raise ValueError("lead3 is reserved for the computed baseline")
    for r in rows:
        missing = [m for m in models if not isinstance(r.get("predictions", {}).get(m), str)]
        if missing:
            raise ValueError(f"{r['id']}: missing predictions for {missing}")
    per = {name: {k: [] for k in METRICS} for name in ["lead3", *models]}
    summaries = {name: [] for name in per}
    for r in rows:
        reference = sentences(r["reference"])
        candidates = {"lead3": "\n".join(lead3_sentences(r["article"])),
                      # Abstractive outputs are one string; split on sentence ends for rougeLsum.
                      **{m: "\n".join(_split(r["predictions"][m])) for m in models}}
        record = {"id": r["id"], "rouge": {}, "words": {}, "generation": {}}
        for name, candidate in candidates.items():
            summaries[name].append(candidate)
            result = scorer.score(reference, candidate)
            for k in METRICS:
                per[name][k].append(result[k].fmeasure)
            record["rouge"][name] = {k: result[k].fmeasure for k in METRICS}
            record["words"][name] = len(candidate.split())
        if per_article is not None:
            for m in models:
                meta = r.get("generation", {}).get(m)
                record["generation"][m] = None if meta is None else {
                    "input_tokens": meta["input_tokens"], "truncated": meta["truncated"],
                    "output_tokens": meta["output_tokens"],
                    "hit_max_new_tokens": meta["hit_max_new_tokens"],
                    "failed": meta["error"] is not None,
                    "empty_prediction": not r["predictions"][m].strip()}
            per_article.append(record)
    report = {"status": status, "n_articles": len(rows), "rouge": "rouge-score, use_stemmer=True",
              "coverage": coverage, "models": {}}
    for name, values in per.items():
        entry = {k: {"mean": sum(v) / len(v), "ci95": bootstrap_mean(v, n_resamples, seed)}
                 for k, v in values.items()}
        if name != "lead3":
            entry["minus_lead3"] = {
                k: {"mean": sum(a - b for a, b in zip(values[k], per["lead3"][k])) / len(rows),
                    "ci95": bootstrap_mean([a - b for a, b in zip(values[k], per["lead3"][k])],
                                           n_resamples, seed)}
                for k in METRICS}
        entry["mean_words"] = sum(len(c.split()) for c in summaries[name]) / len(rows)
        if name != "lead3":
            entry["generation"] = _generation_summary(rows, name)
        report["models"][name] = entry
    # Paired model-vs-model differences (a minus b), e.g. CNN/DM-tuned minus original T5.
    report["pairwise"] = {
        f"{a}_minus_{b}": {k: {"mean": sum(x - y for x, y in zip(per[a][k], per[b][k])) / len(rows),
                               "ci95": bootstrap_mean([x - y for x, y in zip(per[a][k], per[b][k])],
                                                      n_resamples, seed)}
                           for k in METRICS}
        for i, a in enumerate(models) for b in models[i + 1:]}
    return report


def _generation_summary(rows, name):
    """Truncation, length-cap and failure counts recorded by generate_summaries.py, if present."""
    meta = [r.get("generation", {}).get(name) for r in rows]
    if any(m is None for m in meta):
        return "not_recorded"
    return {"truncated_inputs": sum(m["truncated"] for m in meta),
            "mean_input_tokens": sum(m["input_tokens"] for m in meta) / len(meta),
            "hit_max_new_tokens": sum(m["hit_max_new_tokens"] for m in meta),
            "mean_output_tokens": sum(m["output_tokens"] for m in meta) / len(meta),
            "failures": sum(m["error"] is not None for m in meta),
            "empty_predictions": sum(not r["predictions"][name].strip() for r in rows)}


def _split(text):
    import re
    parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]
    return parts or [text]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--ids", type=Path, help="frozen id list the rows must cover exactly")
    parser.add_argument("--limit", type=int, help="expect only the first LIMIT frozen ids (smoke runs)")
    parser.add_argument("--status", default="measured", help='e.g. "smoke_not_evidence" for tiny runs')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-article", type=Path,
                        help="text-free per-article metrics JSON (created exclusively)")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the input")
    if args.limit and not args.ids:
        parser.error("--limit needs --ids")
    if args.per_article and (args.per_article.exists() or args.per_article.is_symlink()
                             or args.per_article.resolve() in (args.input.resolve(),
                                                               args.output.resolve())):
        parser.error("--per-article must be a new file, distinct from --input and --output")
    ids = args.ids.read_text().split()[:args.limit] if args.ids else None
    per_article = [] if args.per_article else None
    report = score(read_jsonl(args.input), args.bootstrap, status=args.status, ids=ids,
                   per_article=per_article)
    if per_article is not None:
        if ids is not None:
            order = {i: n for n, i in enumerate(ids)}
            per_article.sort(key=lambda rec: order[rec["id"]])
        args.per_article.parent.mkdir(parents=True, exist_ok=True)
        with open(args.per_article, "x", encoding="utf-8") as handle:
            json.dump({"status": args.status, "metrics": list(METRICS),
                       "rouge": "rouge-score, use_stemmer=True; F-measure",
                       "coverage": report["coverage"], "articles": per_article}, handle)
            handle.write("\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: round(v[k]["mean"] * 100, 2) for k in METRICS}
                      for m, v in report["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
