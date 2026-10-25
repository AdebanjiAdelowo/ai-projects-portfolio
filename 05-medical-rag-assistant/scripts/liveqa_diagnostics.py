"""Failure analysis and metric-sensitivity diagnostics for the LiveQA-Med open protocol.

Descriptive only: nothing here is tuned, and these numbers must not be used to
pick a retriever configuration (that needs separate development data, see
scripts/medquad_dev_eval.py). The headline metrics stay those of
run_liveqa_eval.py / dense_liveqa_eval.py; this script explains them.

Per retriever and query variant it reports
  - where the first correct answer lands (rank buckets up to depth 1000),
  - judged@10: share of the top 10 that carries any judgment (pool-bias check;
    unjudged answers count as wrong in the headline metrics),
  - condensed nDCG@10 (unjudged answers removed before cutting at 10; Sakai 2007)
    and duplicate-credit nDCG@10 (an unjudged answer whose text equals a judged
    answer inherits its grade) as sensitivity analyses. Neither is corrected
    ground truth and the headline nDCG@10 is not a lower bound: newly found
    relevant answers also raise the ideal DCG, so nDCG can move either way.
    Condensed scores rank only the assessors' selected (judged) answers and
    carry that selection bias,
  - descriptive breakdowns by LiveQA question type,
and a near-duplicate check between LiveQA questions and MedQuAD questions.

Example (BM25 only, ~20 s; add --dense for MiniLM and hybrid, ~3 min CPU):
  python scripts/liveqa_diagnostics.py --medquad ../data/MedQuAD \
      --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
      --output results/liveqa_diagnostics_v1_conflict_max.json
"""
import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_baseline import BM25, bootstrap_ci, tokenize  # noqa: E402
from run_liveqa_eval import (K, MIN_GRADE, QRELS_NAME, QUESTIONS_XML, build_benchmark,  # noqa: E402
                             doc_text, squash)
from eval_artifacts import (cache_fingerprint, check_cache_path, check_output, load_cache,  # noqa: E402
                            save_cache, write_json_exclusive)

DEPTH = 1000
RANK_BUCKETS = ((1, 1), (2, 10), (11, 100), (101, 1000))


def ndcg(ranking, grades, k=K):
    dcg = sum((2 ** grades.get(d, 0) - 1) / math.log2(r + 2) for r, d in enumerate(ranking[:k]))
    ideal = sorted((2 ** g - 1 for g in grades.values() if g > 0), reverse=True)[:k]
    best = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / best if best else 0.0


def text_key(text):
    return " ".join(tokenize(text))


def duplicate_grades(grades, docs):
    """Extend judgments to unjudged corpus answers whose normalized text equals a judged one."""
    by_text = defaultdict(list)
    for doc_id, doc in docs.items():
        by_text[text_key(doc["answer"])].append(doc_id)
    extended = dict(grades)
    for doc_id, grade in grades.items():
        for twin in by_text[text_key(docs[doc_id]["answer"])]:
            if twin not in grades:
                extended[twin] = max(grade, extended.get(twin, grade))
    return extended


def first_correct_rank(ranking, grades):
    return next((r + 1 for r, d in enumerate(ranking) if grades.get(d, 0) >= MIN_GRADE), None)


def bucket(rank):
    if rank is None:
        return f">{DEPTH}"
    return next(f"{lo}-{hi}" if lo != hi else str(lo) for lo, hi in RANK_BUCKETS if lo <= rank <= hi)


def question_types(path):
    types = {}
    for item in ET.parse(path).getroot():
        found = [t.text.strip().lower() for t in item.iter("TYPE") if t.text]
        types[item.get("qid")] = found[0] if found else "unannotated"
    return types


def near_duplicates(questions, docs):
    """Max token-set Jaccard of each LiveQA question variant against all MedQuAD questions."""
    medquad = {frozenset(tokenize(d["question"])) for d in docs.values() if d["question"]}
    postings = defaultdict(list)
    for tokens in medquad:
        for t in tokens:
            postings[t].append(tokens)
    out = {}
    for variant in ("original", "summary"):
        best = []
        for q in questions.values():
            tokens = frozenset(tokenize(q[variant]))
            candidates = {c for t in tokens for c in postings.get(t, ())}
            best.append(max((len(tokens & c) / len(tokens | c) for c in candidates), default=0.0))
        out[variant] = {"n": len(best), "jaccard_ge_0.5": sum(b >= 0.5 for b in best),
                        "jaccard_ge_0.8": sum(b >= 0.8 for b in best),
                        "jaccard_eq_1": sum(b == 1.0 for b in best),
                        "median_max_jaccard": sorted(best)[len(best) // 2]}
    return out


def diagnose(rankings, open_questions, docs, types, n_resamples):
    rows = []
    for qid, grades in open_questions.items():
        ranking = rankings[qid]
        judged_ranking = [d for d in ranking if d in grades]
        dup = duplicate_grades(grades, docs)
        rows.append({
            "id": qid, "type": types.get(qid, "unannotated"),
            "n_correct_in_corpus": sum(g >= MIN_GRADE for g in grades.values()),
            "first_correct_rank": first_correct_rank(ranking, grades),
            "judged_at_10": sum(d in grades for d in ranking[:K]) / K,
            "ndcg_at_10": ndcg(ranking, grades),
            "condensed_ndcg_at_10": ndcg(judged_ranking, grades),
            "duplicate_credit_ndcg_at_10": ndcg(ranking, dup),
            "unjudged_duplicates_of_correct_in_top10": sum(
                d not in grades and dup.get(d, 0) >= MIN_GRADE for d in ranking[:K]),
        })
    summary = {"n": len(rows), "first_correct_rank_buckets": defaultdict(int)}
    for r in rows:
        summary["first_correct_rank_buckets"][bucket(r["first_correct_rank"])] += 1
    summary["first_correct_rank_buckets"] = dict(summary["first_correct_rank_buckets"])
    for key in ("judged_at_10", "ndcg_at_10", "condensed_ndcg_at_10", "duplicate_credit_ndcg_at_10"):
        values = [r[key] for r in rows]
        summary[f"mean_{key}"] = sum(values) / len(values)
        summary[f"{key}_95ci"] = bootstrap_ci(values, n_resamples)
    summary["queries_with_unjudged_duplicate_of_correct_in_top10"] = sum(
        r["unjudged_duplicates_of_correct_in_top10"] > 0 for r in rows)
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    summary["by_question_type"] = {
        t: {"n": len(rs), "mean_ndcg_at_10": sum(r["ndcg_at_10"] for r in rs) / len(rs),
            "hit_at_10": sum(r["first_correct_rank"] is not None and r["first_correct_rank"] <= K
                             for r in rs) / len(rs)}
        for t, rs in sorted(by_type.items(), key=lambda item: -len(item[1]))}
    summary["per_query"] = rows
    return summary


def dense_rankings(args, bench, doc_ids):
    import torch
    from dense_liveqa_eval import embed, rrf  # noqa: F401  (rrf re-exported for callers)
    docs, questions, open_q = bench["docs"], bench["questions"], bench["open_questions"]
    texts = [doc_text(docs[d]["question"], docs[d]["answer"], "question_and_answer") for d in doc_ids]
    expected = cache_fingerprint(doc_ids, texts, args.model, args.model_revision, args.max_length,
                                 "question_and_answer")
    cache = args.embedding_cache
    if cache and cache.exists():
        doc_vectors = load_cache(cache, expected)  # raises CacheMismatch before any scoring
    else:
        doc_vectors, _ = embed(texts, args.model, args.model_revision, 64, args.max_length)
        if cache:
            save_cache(cache, doc_vectors, expected)
    out = {}
    for variant in ("original", "summary"):
        qids = list(open_q)
        query_vectors, _ = embed([questions[q][variant] for q in qids], args.model,
                                 args.model_revision, 64, args.max_length)
        similarity = query_vectors @ doc_vectors.T
        out[variant] = {q: [doc_ids[i] for i in torch.topk(similarity[n], DEPTH).indices.tolist()]
                        for n, q in enumerate(qids)}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    relevant = {d for grades in open_q.values() for d, g in grades.items() if g >= MIN_GRADE}
    lengths = {d: len(tokenizer(t)["input_ids"]) for d, t in zip(doc_ids, texts)}
    truncation = {
        "max_length": args.max_length,
        "corpus_share_truncated": sum(n > args.max_length for n in lengths.values()) / len(lengths),
        "correct_answers_share_truncated": sum(lengths[d] > args.max_length for d in relevant) / len(relevant),
        "original_queries_truncated": sum(len(tokenizer(questions[q]["original"])["input_ids"]) > args.max_length
                                          for q in open_q),
    }
    return out, truncation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--medquad", type=Path, required=True)
    parser.add_argument("--liveqa", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--conflict-policy", choices=("max", "min"), default="max")
    parser.add_argument("--corpus-version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--dense", action="store_true", help="Also diagnose MiniLM dense and RRF hybrid")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model-revision", default="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--embedding-cache", type=Path,
                        help="Optional .pt file (outside git) to reuse corpus embeddings")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    qrels_dir = args.qrels_dir
    nested = qrels_dir / "QA-TestSet-LiveQA-Med-Qrels-2479-Answers"
    if not (qrels_dir / QRELS_NAME).exists() and (nested / QRELS_NAME).exists():
        qrels_dir = nested
    inputs = (args.medquad, args.liveqa, args.qrels_dir, qrels_dir)
    check_output(args.output, inputs=inputs, caches=(args.embedding_cache,))
    check_cache_path(args.embedding_cache, inputs=inputs)

    bench = build_benchmark(args.medquad, args.liveqa, qrels_dir, args.conflict_policy,
                            args.corpus_version)
    docs, questions, open_q = bench["docs"], bench["questions"], bench["open_questions"]
    types = question_types(args.liveqa / QUESTIONS_XML)
    doc_ids = list(docs)
    bm25 = BM25([{"id": d, "text": doc_text(docs[d]["question"], docs[d]["answer"], "question_and_answer")}
                 for d in doc_ids])
    rankings = {("bm25", v): {q: [d for d, _ in bm25.search(questions[q][v], DEPTH)] for q in open_q}
                for v in ("original", "summary")}
    report = {"status": "measured", "kind": "diagnostic (not a tuning signal)", "k": K,
              "depth": DEPTH, "min_grade_correct": MIN_GRADE, "data": bench["data"],
              "near_duplicate_questions_vs_medquad": near_duplicates(questions, docs), "open": {}}
    if args.dense:
        from dense_liveqa_eval import rrf
        dense, report["dense_truncation"] = dense_rankings(args, bench, doc_ids)
        report["encoder"] = {"model": args.model, "revision": args.model_revision,
                             "max_length": args.max_length}
        for v in ("original", "summary"):
            rankings[("dense", v)] = dense[v]
            rankings[("hybrid_rrf_bm25_dense", v)] = {
                q: rrf(dense[v][q], rankings[("bm25", v)][q])[:DEPTH] for q in open_q}
    for (name, variant), ranks in rankings.items():
        report["open"][f"{name}__{variant}_query"] = diagnose(ranks, open_q, docs, types, args.bootstrap)

    write_json_exclusive(args.output, report)
    print(json.dumps({"near_duplicates": report["near_duplicate_questions_vs_medquad"],
                      "truncation": report.get("dense_truncation"),
                      **{n: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                             if k.startswith("mean_") or k in ("first_correct_rank_buckets",
                                                               "queries_with_unjudged_duplicate_of_correct_in_top10")}
                         for n, r in report["open"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
