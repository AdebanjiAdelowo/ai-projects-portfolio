"""Run CPU-only BM25 retrieval evaluation on a frozen JSON corpus and questions."""
import argparse
import json
from pathlib import Path

from retrieval_baseline import BM25, assert_source_disjoint, evaluate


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
        assert_source_disjoint(read_list(args.tuning_questions), questions)

    document_ids = {doc["id"] for doc in documents}
    for q in questions:
        if not set(q["relevant_ids"]).issubset(document_ids):
            raise ValueError(f"Question {q['id']} references missing document IDs")

    result = evaluate(BM25(documents), questions, k=args.k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"n": result["n"], "mean_recall_at_k": result["mean_recall_at_k"],
                      "mean_ndcg_at_k": result["mean_ndcg_at_k"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
