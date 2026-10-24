"""Score summarization predictions with reference ROUGE and paired uncertainty vs Lead-3.

Input: JSONL from generate_summaries.py ({id, article, reference, predictions}).
Uses Google's rouge-score (stemmed ROUGE-1/2/Lsum, the CNN/DM convention) and
adds Lead-3 computed from each article. For every model it reports the mean
with a 95% bootstrap CI and the paired difference to Lead-3 (resampling
articles jointly), so "beats Lead-3" is a claim with an interval.

Example:
  pip install rouge-score==0.1.2
  python scripts/score_predictions.py --input outputs/cnndm_test500_predictions.jsonl \
      --output results/cnndm_test500_scores.json
"""
import argparse
import json
import random
import sys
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


def score(rows, n_resamples=1000, seed=0, status="measured"):
    from rouge_score import rouge_scorer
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
        for name, candidate in candidates.items():
            summaries[name].append(candidate)
            result = scorer.score(reference, candidate)
            for k in METRICS:
                per[name][k].append(result[k].fmeasure)
    report = {"status": status, "n_articles": len(rows), "rouge": "rouge-score, use_stemmer=True",
              "models": {}}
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
    parser.add_argument("--status", default="measured", help='e.g. "smoke_not_evidence" for tiny runs')
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the input")
    report = score(read_jsonl(args.input), args.bootstrap, status=args.status)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: round(v[k]["mean"] * 100, 2) for k in METRICS}
                      for m, v in report["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
