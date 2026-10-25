"""Frozen candidate: hybrid retrieval + cross-encoder re-ranking on LiveQA-Med (MED-05, v3).

Every setting below was fixed on the MedQuAD development split
(scripts/medquad_dev_eval.py, results/medquad_dev_{select,confirm}_v1.json)
before this script touched LiveQA questions. Do not change them after looking
at LiveQA results; a changed setting needs a new dev selection and a new version.

  first stage   BM25 (k1=1.5, b=0.75) + all-MiniLM-L6-v2 (mean pooling, 256 tokens)
                over question + answer text, fused by RRF (k=60, equal weights)
  re-ranker     cross-encoder/ms-marco-MiniLM-L6-v2 @233902d, scores (query, answer
                text) pairs truncated to 512 tokens, re-orders the top 50
  protocols     open (corpus v2) and pool, both query variants, as in run_liveqa_eval
                (pool: the cross-encoder orders each question's judged answers)

  python scripts/rerank_liveqa_eval.py --medquad ../data/MedQuAD \
      --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
      --conflict-policy max --output results/liveqa_rerank_v3_conflict_max.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_baseline import BM25, paired_bootstrap_ci  # noqa: E402
from run_liveqa_eval import K, MIN_GRADE, QRELS_NAME, build_benchmark, doc_text, with_ci  # noqa: E402
from dense_liveqa_eval import rrf, score_rankings  # noqa: E402

RERANK_DEPTH = 50
RERANK_MAX_LENGTH = 512
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def rerank(query, ranking, answer_text, scorer, depth=RERANK_DEPTH):
    """Re-order the first ``depth`` ids by ``scorer(query, texts)``; keep the tail as is."""
    head = ranking[:depth]
    if not head:
        return list(ranking)
    scores = scorer(query, [answer_text(d) for d in head])
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    return [head[i] for i in order] + list(ranking[depth:])


def cross_encoder_scorer(model_id=RERANKER, revision=RERANKER_REVISION):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()

    def score(query, texts):
        with torch.no_grad():
            enc = tokenizer([query] * len(texts), texts, padding=True, truncation="only_second",
                            max_length=RERANK_MAX_LENGTH, return_tensors="pt")
            return model(**enc).logits[:, 0].tolist()
    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--medquad", type=Path, required=True)
    parser.add_argument("--liveqa", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--conflict-policy", choices=("max", "min"), default="max")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model-revision", default="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    parser.add_argument("--embedding-cache", type=Path,
                        help="Optional .pt file (outside git) to reuse corpus embeddings")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    qrels_dir = args.qrels_dir
    nested = qrels_dir / "QA-TestSet-LiveQA-Med-Qrels-2479-Answers"
    if not (qrels_dir / QRELS_NAME).exists() and (nested / QRELS_NAME).exists():
        qrels_dir = nested

    import torch
    from dense_liveqa_eval import embed
    bench = build_benchmark(args.medquad, args.liveqa, qrels_dir, args.conflict_policy, "v2")
    docs, questions, open_q, pool = bench["docs"], bench["questions"], bench["open_questions"], bench["pool_answers"]
    doc_ids = list(docs)
    texts = [doc_text(docs[d]["question"], docs[d]["answer"], "question_and_answer") for d in doc_ids]
    cache = args.embedding_cache
    if cache and cache.exists():
        payload = torch.load(cache)
        if payload["doc_ids"] != doc_ids or payload["revision"] != args.model_revision:
            raise ValueError(f"{cache} was built for a different corpus or model revision")
        doc_vectors = payload["vectors"]
    else:
        doc_vectors, _ = embed(texts, args.model, args.model_revision, 64, 256)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"doc_ids": doc_ids, "revision": args.model_revision, "vectors": doc_vectors}, cache)
    bm25 = BM25([{"id": d, "text": t} for d, t in zip(doc_ids, texts)])
    scorer = cross_encoder_scorer()
    report = {"status": "measured", "version": "v3 (frozen on MedQuAD dev, corpus v2)", "k": K,
              "min_grade_correct": MIN_GRADE,
              "first_stage": {"bm25": {"k1": 1.5, "b": 0.75},
                              "encoder": {"model": args.model, "revision": args.model_revision,
                                          "max_length": 256},
                              "fusion": {"method": "reciprocal_rank_fusion", "k": 60, "weights": [1, 1]}},
              "reranker": {"model": RERANKER, "revision": RERANKER_REVISION, "depth": RERANK_DEPTH,
                           "max_length": RERANK_MAX_LENGTH, "document_text": "answer"},
              "data": bench["data"], "open": {}, "pool": {}, "paired": {}}
    started = time.time()
    for variant in ("original", "summary"):
        qids = list(open_q)
        query_vectors, _ = embed([questions[q][variant] for q in qids], args.model, args.model_revision, 64, 256)
        similarity = query_vectors @ doc_vectors.T
        hybrid, reranked = {}, {}
        for n, q in enumerate(qids):
            dense = [doc_ids[i] for i in torch.topk(similarity[n], 1000).indices.tolist()]
            lexical = [d for d, _ in bm25.search(questions[q][variant], 1000)]
            hybrid[q] = rrf(dense, lexical)
            reranked[q] = rerank(questions[q][variant], hybrid[q], lambda d: docs[d]["answer"], scorer)
        results = {name: with_ci(score_rankings(r, questions, open_q), args.bootstrap)
                   for name, r in (("hybrid_rrf_bm25_dense", hybrid), ("hybrid_ce_rerank50", reranked))}
        for name, result in results.items():
            report["open"][f"{name}__{variant}_query"] = result
        report["paired"][f"open/rerank_minus_hybrid__{variant}_query"] = paired_bootstrap_ci(
            results["hybrid_ce_rerank50"]["per_query"], results["hybrid_rrf_bm25_dense"]["per_query"],
            "ndcg_at_k", args.bootstrap)

        pool_q = {q: j for q, j in sorted(bench["qrels"].items()) if any(g >= MIN_GRADE for g in j.values())}
        pool_rankings = {q: rerank(questions[q][variant], sorted(j), lambda a: pool[a][1], scorer, depth=len(j))
                         for q, j in pool_q.items()}
        report["pool"][f"ce__{variant}_query"] = with_ci(
            score_rankings(pool_rankings, questions, pool_q), args.bootstrap)
    report["seconds"] = round(time.time() - started, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({f"{p}/{n}": {"n": r["n"], "ndcg@10": round(r["mean_ndcg_at_k"], 3),
                                   "ci": [round(x, 3) for x in r["bootstrap_95ci"]["ndcg_at_k"]]}
                      for p in ("open", "pool") for n, r in report[p].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
