"""Dense and hybrid retrieval on the same LiveQA-Med protocols as run_liveqa_eval.py (MED-05).

Embeds MedQuAD answers with a sentence encoder (mean pooling + L2 norm, the
sentence-transformers recipe for all-MiniLM-L6-v2), ranks by cosine similarity,
and fuses with BM25 by reciprocal rank fusion (RRF, k=60). Nothing is tuned on
the test questions: model, pooling, truncation and RRF k are fixed up front.
The corpus, judged-answer mapping and graded qrels come from
run_liveqa_eval.build_benchmark, so results are directly comparable to BM25.

CPU is enough for all-MiniLM-L6-v2 (22M parameters); larger encoders belong on
a GPU host. Example:
  python scripts/dense_liveqa_eval.py --medquad ../data/MedQuAD \
      --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
      --model sentence-transformers/all-MiniLM-L6-v2 \
      --model-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
      --output results/liveqa_dense_minilm_v1_conflict_max.json
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_baseline import BM25, evaluate  # noqa: E402
from run_liveqa_eval import (K, MIN_GRADE, QRELS_NAME, build_benchmark, doc_text,  # noqa: E402
                             with_ci)

RRF_K = 60


class RankedLists:
    """Adapter so precomputed rankings can be scored with retrieval_baseline.evaluate."""

    def __init__(self, rankings):
        self.rankings = rankings

    def search(self, query_id, k):
        return [(doc_id, 0.0) for doc_id in self.rankings[query_id][:k]]


def rrf(*rankings, k=RRF_K, depth=1000):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking[:depth]):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return [d for d, _ in sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))]


@functools.lru_cache(maxsize=2)
def load_encoder(model_id, revision):
    """Load once per process; the pool protocol embeds per question."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).to(device).eval()
    return tokenizer, model, device


def embed(texts, model_id, revision, batch_size, max_length):
    import torch
    tokenizer, model, device = load_encoder(model_id, revision)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            chunks.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
    return torch.cat(chunks), device


def score_rankings(rankings, questions, judged):
    evaluated = [{"id": qid, "question": qid, "relevance": grades} for qid, grades in judged.items()]
    return evaluate(RankedLists(rankings), evaluated, k=K, min_grade=MIN_GRADE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--medquad", type=Path, required=True)
    parser.add_argument("--liveqa", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model-revision", default="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--conflict-policy", choices=("max", "min"), default="max")
    parser.add_argument("--corpus-version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    qrels_dir = args.qrels_dir
    nested = qrels_dir / "QA-TestSet-LiveQA-Med-Qrels-2479-Answers"
    if not (qrels_dir / QRELS_NAME).exists() and (nested / QRELS_NAME).exists():
        qrels_dir = nested

    import torch
    bench = build_benchmark(args.medquad, args.liveqa, qrels_dir, args.conflict_policy,
                            args.corpus_version)
    docs, questions, open_q = bench["docs"], bench["questions"], bench["open_questions"]
    pool = bench["pool_answers"]
    doc_ids = list(docs)
    started = time.time()
    doc_vectors, device = embed([doc_text(docs[d]["question"], docs[d]["answer"], "question_and_answer")
                                 for d in doc_ids], args.model, args.model_revision,
                                args.batch_size, args.max_length)
    embed_seconds = round(time.time() - started, 1)
    bm25 = BM25([{"id": d, "text": doc_text(docs[d]["question"], docs[d]["answer"], "question_and_answer")}
                 for d in doc_ids])
    report = {"status": "measured", "k": K, "min_grade_correct": MIN_GRADE,
              "encoder": {"model": args.model, "revision": args.model_revision, "pooling": "mean+l2",
                          "max_length": args.max_length, "device": device,
                          "corpus_embedding_seconds": embed_seconds},
              "fusion": {"method": "reciprocal_rank_fusion", "k": RRF_K, "depth": 1000, "tuned": False},
              "data": bench["data"], "open": {}, "pool": {}}

    for variant in ("original", "summary"):
        qids = list(open_q)
        query_vectors, _ = embed([questions[q][variant] for q in qids], args.model, args.model_revision,
                                 args.batch_size, args.max_length)
        similarity = query_vectors @ doc_vectors.T
        dense = {q: [doc_ids[i] for i in torch.topk(similarity[n], 1000).indices.tolist()]
                 for n, q in enumerate(qids)}
        lexical = {q: [d for d, _ in bm25.search(questions[q][variant], 1000)] for q in qids}
        hybrid = {q: rrf(dense[q], lexical[q]) for q in qids}
        for name, rankings in (("dense", dense), ("hybrid_rrf_bm25_dense", hybrid)):
            report["open"][f"{name}__{variant}_query"] = with_ci(
                score_rankings(rankings, questions, open_q), args.bootstrap)

        # Pool re-ranking: order each question's judged answers by cosine similarity.
        pool_q = {q: j for q, j in sorted(bench["qrels"].items()) if any(g >= MIN_GRADE for g in j.values())}
        pool_rankings = {}
        for q, judged in pool_q.items():
            ids = list(judged)
            vectors, _ = embed([doc_text(*pool[a], "question_and_answer") for a in ids], args.model,
                               args.model_revision, args.batch_size, args.max_length)
            query, _ = embed([questions[q][variant]], args.model, args.model_revision, 1, args.max_length)
            order = torch.argsort(-(vectors @ query[0]), stable=True).tolist()
            pool_rankings[q] = [ids[i] for i in order]
        report["pool"][f"dense__{variant}_query"] = with_ci(
            score_rankings(pool_rankings, questions, pool_q), args.bootstrap)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({f"{p}/{n}": {"n": r["n"], "ndcg@10": round(r["mean_ndcg_at_k"], 3),
                                   "recall@10": round(r["mean_recall_at_k"], 3),
                                   "ci_ndcg": [round(x, 3) for x in r["bootstrap_95ci"]["ndcg_at_k"]]}
                      for p in ("open", "pool") for n, r in report[p].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
