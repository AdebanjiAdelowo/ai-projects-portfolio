"""Run CPU-only BM25 retrieval evaluation on a frozen JSON corpus and questions."""
import argparse
import json
from pathlib import Path

from retrieval_baseline import (BM25, assert_question_disjoint, assert_source_disjoint,
                                bootstrap_ci, evaluate, relevance_of)


def read_list(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"{path} must contain a JSON list of objects")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--tuning-questions", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-grade", type=int, default=1,
                        help="Lowest relevance grade counted as relevant for recall/MRR")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="Query bootstrap resamples for 95%% CIs (0 disables)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inputs = [args.documents, args.questions]
    if args.tuning_questions:
        inputs.append(args.tuning_questions)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Output path must not overwrite an input file")
    if args.k < 1:
        parser.error("--k must be positive")

    documents = read_list(args.documents)
    questions = read_list(args.questions)
    if args.tuning_questions:
        tuning = read_list(args.tuning_questions)
        assert_source_disjoint(tuning, questions)
        if all("question" in q for q in tuning):
            assert_question_disjoint(tuning, questions)

    document_ids = {doc["id"] for doc in documents}
    for q in questions:
        if not set(relevance_of(q, args.min_grade)).issubset(document_ids):
            raise ValueError(f"Question {q['id']} references missing document IDs")

    result = evaluate(BM25(documents), questions, k=args.k, min_grade=args.min_grade)
    if args.bootstrap and result["n"]:
        result["bootstrap_95ci"] = {
            key: bootstrap_ci([r[key] for r in result["per_query"]], args.bootstrap)
            for key in ("recall_at_k", "ndcg_at_k", "mrr_at_k")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"n": result["n"], "mean_recall_at_k": result["mean_recall_at_k"],
                      "mean_ndcg_at_k": result["mean_ndcg_at_k"],
                      "mean_mrr_at_k": result["mean_mrr_at_k"],
                      "bootstrap_95ci": result.get("bootstrap_95ci"),
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
