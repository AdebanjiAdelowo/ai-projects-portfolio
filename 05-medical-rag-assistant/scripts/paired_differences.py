"""Paired query-bootstrap differences between saved LiveQA-Med results (no data needed).

Reads the per-query scores already stored in results/*.json, so the README's
"minus BM25" column can be regenerated without re-running any retriever.

  python scripts/paired_differences.py --policy max
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retrieval_baseline import paired_bootstrap_ci  # noqa: E402

# (protocol, candidate file, candidate key, baseline file, baseline key)
COMPARISONS = [
    ("open", "dense", "dense__original_query", "bm25", "bm25_question_and_answer__original_query"),
    ("open", "dense", "hybrid_rrf_bm25_dense__original_query", "bm25",
     "bm25_question_and_answer__original_query"),
    ("open", "dense", "dense__summary_query", "bm25", "bm25_question_and_answer__summary_query"),
    ("open", "dense", "hybrid_rrf_bm25_dense__summary_query", "bm25",
     "bm25_question_and_answer__summary_query"),
    ("open", "dense", "hybrid_rrf_bm25_dense__original_query", "dense", "dense__original_query"),
    ("pool", "dense", "dense__original_query", "bm25", "bm25_question_and_answer__original_query"),
    ("pool", "dense", "dense__summary_query", "bm25", "bm25_question_and_answer__summary_query"),
    ("pool", "bm25", "bm25_question_and_answer__original_query", "bm25", "hashed_random_order"),
]
FILES = {"bm25": "liveqa_bm25_v1_conflict_{policy}.json",
         "dense": "liveqa_dense_minilm_v1_conflict_{policy}.json"}


def compare(results_dir, policy, n_resamples=2000):
    loaded = {name: json.loads((results_dir / pattern.format(policy=policy)).read_text())
              for name, pattern in FILES.items()}
    out = {}
    for protocol, cand_file, cand, base_file, base in COMPARISONS:
        a, b = loaded[cand_file][protocol][cand], loaded[base_file][protocol][base]
        out[f"{protocol}/{cand} - {base}"] = {
            key: paired_bootstrap_ci(a["per_query"], b["per_query"], key, n_resamples)
            for key in ("ndcg_at_k", "recall_at_k", "mrr_at_k")}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--policy", choices=("max", "min"), default="max")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = {"policy": args.policy, "method": "percentile bootstrap of per-query differences, seed 0",
              "comparisons": compare(args.results_dir, args.policy, args.bootstrap)}
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    for name, metrics in report["comparisons"].items():
        m = metrics["ndcg_at_k"]
        print(f"{name}: n={m['n']} nDCG@10 diff {m['mean_difference']:+.3f} "
              f"[{m['bootstrap_95ci'][0]:+.3f}, {m['bootstrap_95ci'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
