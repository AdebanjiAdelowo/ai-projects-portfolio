"""Development-set retrieval experiments on MedQuAD's own questions (no LiveQA queries).

Purpose: choose retrieval settings without touching the LiveQA-Med test
questions. Queries are MedQuAD questions from the 9 subsets that ship answers;
an answer is relevant (grade 1) when it has the same normalized focus and
question type as the query. Because the query text is the indexed question of
its own relevant answers, the index here is answer-only.

Separation from the LiveQA-Med test protocol:
  - every (focus, qtype) group whose answers carry a LiveQA judgment is excluded,
  - every group whose focus matches a LiveQA test FOCUS annotation (normalized
    token equality or containment) is excluded,
  - the remaining groups are split, by group, into 'select' and 'confirm' halves
    (seed 0). Settings are chosen on 'select' and checked once on 'confirm'.
LiveQA files are read only to build these exclusions; LiveQA questions are never
issued as queries and LiveQA grades never enter a score.

Limits of that separation: groups are (focus, question type) pairs, not source
institutions. The same nine NIH sources feed both halves and the LiveQA open
corpus, and a condition can recur under a differently worded focus, so select
and confirm are not independent samples of sources. The LiveQA BM25, dense and
hybrid results and some LiveQA failure cases had already been inspected when the
candidate experiments here were chosen, so later LiveQA runs are not blind.

Caveat: MedQuAD questions are templated ("What are the symptoms of X ?"), unlike
consumer questions, so corpus-side choices (BM25 parameters, fusion, document
chunking, re-ranking depth) transfer more plausibly than query-side ones.

  python scripts/medquad_dev_eval.py --medquad ../data/MedQuAD \
      --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
      --split select --experiments bm25 --output results/medquad_dev_select_bm25.json
"""
import argparse
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_baseline import BM25, bootstrap_ci, evaluate, paired_bootstrap_ci, tokenize  # noqa: E402
from run_liveqa_eval import (QRELS_NAME, QUESTIONS_XML, load_medquad, load_pool_answers,  # noqa: E402
                             load_qrels, ANSWERS_NAME, consistent)
from eval_artifacts import (cache_fingerprint, check_cache_path, check_output, load_cache,  # noqa: E402
                            save_cache, write_json_exclusive)

K = 10
QUERIES_PER_SPLIT = 400
DEPTH = 1000


def norm(text):
    return " ".join(tokenize(text))


def liveqa_foci(liveqa):
    root = ET.parse(Path(liveqa) / QUESTIONS_XML).getroot()
    return {norm(f.text) for f in root.iter("FOCUS") if f.text and norm(f.text)}


def judged_corpus_ids(docs, qrels_dir):
    """Corpus answers that carry any LiveQA judgment (same text mapping as the test)."""
    pool = load_pool_answers(Path(qrels_dir) / ANSWERS_NAME)
    qrels, _ = load_qrels(Path(qrels_dir) / QRELS_NAME, "max")
    judged = {a for answers in qrels.values() for a in answers}
    by_document = defaultdict(list)
    for doc in docs.values():
        by_document[doc["id"].rsplit("_Sec", 1)[0]].append(doc)
    hit = set()
    for answer_id in judged:
        text = pool[answer_id][1]
        hit.update(d["id"] for d in by_document.get(answer_id.rsplit("_Sec", 1)[0], [])
                   if consistent(text, d["answer"]))
    return hit


def focus_overlaps(focus, foci):
    tokens = set(focus.split())
    return any(focus == f or (f and set(f.split()) <= tokens) or (tokens and tokens <= set(f.split()))
               for f in foci)


def build_dev(docs, liveqa, qrels_dir, seed=0, per_split=QUERIES_PER_SPLIT):
    groups = defaultdict(list)
    for doc in docs.values():
        if doc["focus"] and doc["qtype"]:
            groups[(norm(doc["focus"]), doc["qtype"])].append(doc["id"])
    judged = judged_corpus_ids(docs, qrels_dir)
    foci = liveqa_foci(liveqa)
    excluded = {"judged": 0, "liveqa_focus": 0}
    eligible = []
    for key, ids in sorted(groups.items()):
        if judged & set(ids):
            excluded["judged"] += 1
        elif focus_overlaps(key[0], foci):
            excluded["liveqa_focus"] += 1
        else:
            eligible.append(key)
    rng = random.Random(seed)
    rng.shuffle(eligible)
    half = len(eligible) // 2
    splits = {"select": eligible[:half], "confirm": eligible[half:]}
    queries = {}
    for name, keys in splits.items():
        chosen = keys[:per_split]
        queries[name] = []
        for key in chosen:
            ids = sorted(groups[key])
            query_doc = docs[rng.choice(ids)]
            queries[name].append({"id": query_doc["id"], "question": query_doc["question"],
                                  "relevance": {d: 1 for d in ids}, "group": list(key)})
    stats = {"groups": len(groups), "excluded_groups": excluded, "eligible_groups": len(eligible),
             "queries": {n: len(q) for n, q in queries.items()},
             "relevant_per_query_mean": {n: sum(len(q["relevance"]) for q in qs) / len(qs)
                                         for n, qs in queries.items()}}
    assert not ({tuple(q["group"]) for q in queries["select"]}
                & {tuple(q["group"]) for q in queries["confirm"]})
    return queries, stats


class Ranked:
    def __init__(self, rankings):
        self.rankings = rankings

    def search(self, query_id, k):
        return [(d, 0.0) for d in self.rankings[query_id][:k]]


def score(rankings, queries, n_resamples):
    result = evaluate(Ranked(rankings), [dict(q, question=q["id"]) for q in queries], k=K, min_grade=1)
    result["bootstrap_95ci"] = {key: bootstrap_ci([r[key] for r in result["per_query"]], n_resamples)
                                for key in ("ndcg_at_k", "recall_at_k", "mrr_at_k")}
    result["per_query"] = [{k: v for k, v in r.items() if k != "retrieved_ids"} for r in result["per_query"]]
    return result


def bm25_rankings(docs, queries, k1=1.5, b=0.75):
    index = BM25([{"id": d, "text": docs[d]["answer"]} for d in docs], k1=k1, b=b)
    return {q["id"]: [d for d, _ in index.search(q["question"], DEPTH)] for q in queries}


def weighted_rrf(rankings_and_weights, k=60, depth=DEPTH):
    scores = {}
    for ranking, weight in rankings_and_weights:
        for rank, doc_id in enumerate(ranking[:depth]):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank + 1)
    return [d for d, _ in sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))]


def chunk_texts(tokenizer, text, max_length, stride):
    """Overlapping windows of at most max_length-2 word pieces (room for [CLS]/[SEP])."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    width = max_length - 2
    starts = range(0, max(len(ids) - width, 0) + 1, stride) if len(ids) > width else [0]
    chunks = [ids[s:s + width] for s in starts]
    if len(ids) > width and (len(ids) - width) % stride:
        chunks.append(ids[-width:])
    return [tokenizer.decode(c) for c in chunks]


def dense_doc_vectors(docs, args, chunked):
    from dense_liveqa_eval import embed, load_encoder
    doc_ids = list(docs)
    tag = f"{args.model_revision[:7]}_{args.max_length}_{'maxp' if chunked else 'trunc'}_answer_only"
    cache = args.cache_dir / f"medquad_v2_{tag}.pt" if args.cache_dir else None
    started = time.time()
    if chunked:
        stride = args.max_length // 2
        tokenizer = load_encoder(args.model, args.model_revision)[0]
        texts, owners = [], []
        for n, d in enumerate(doc_ids):
            for chunk in chunk_texts(tokenizer, docs[d]["answer"], args.max_length, stride):
                texts.append(chunk)
                owners.append(n)
        chunking = {"method": "maxp", "window_tokens": args.max_length - 2, "stride_tokens": stride}
    else:
        texts, owners, chunking = [docs[d]["answer"] for d in doc_ids], list(range(len(doc_ids))), None
    expected = cache_fingerprint(doc_ids, texts, args.model, args.model_revision, args.max_length,
                                 "answer", chunking=chunking, owners=owners)
    if cache and cache.exists():
        return load_cache(cache, expected), owners, 0.0  # raises CacheMismatch before any scoring
    vectors, _ = embed(texts, args.model, args.model_revision, 64, args.max_length)
    seconds = time.time() - started
    if cache:
        save_cache(cache, vectors, expected)
    return vectors, owners, seconds


def dense_rankings(docs, queries, args, chunked):
    import torch
    from dense_liveqa_eval import embed
    doc_ids = list(docs)
    vectors, owners, seconds = dense_doc_vectors(docs, args, chunked)
    query_vectors, _ = embed([q["question"] for q in queries], args.model, args.model_revision, 64,
                             args.max_length)
    owners_t = torch.tensor(owners)
    out = {}
    for n, q in enumerate(queries):
        sims = vectors @ query_vectors[n]
        # MaxP: a document scores as its best chunk.
        best = torch.full((len(doc_ids),), -2.0).scatter_reduce(0, owners_t, sims, reduce="amax")
        out[q["id"]] = [doc_ids[i] for i in torch.topk(best, DEPTH).indices.tolist()]
    return out, round(seconds, 1)


def cross_encoder_rerank(docs, queries, first_stage, args, depth):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.reranker, revision=args.reranker_revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.reranker, revision=args.reranker_revision).eval()
    out = {}
    with torch.no_grad():
        for q in queries:
            head = first_stage[q["id"]][:depth]
            enc = tokenizer([q["question"]] * len(head), [docs[d]["answer"] for d in head],
                            padding=True, truncation="only_second", max_length=512, return_tensors="pt")
            logits = model(**enc).logits[:, 0]
            order = torch.argsort(-logits, stable=True).tolist()
            out[q["id"]] = [head[i] for i in order] + first_stage[q["id"]][depth:]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--medquad", type=Path, required=True)
    parser.add_argument("--liveqa", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("select", "confirm"), default="select")
    parser.add_argument("--experiments", default="bm25",
                        help="Comma list of: bm25, dense, fusion, maxp, rerank")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model-revision", default="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--reranker-revision", default="233902d25c440f23af6f7d6e94d2946bac0bee0a")
    parser.add_argument("--rerank-depth", type=int, default=50)
    parser.add_argument("--cache-dir", type=Path, help="Embedding cache directory (keep outside git)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    qrels_dir = args.qrels_dir
    nested = qrels_dir / "QA-TestSet-LiveQA-Med-Qrels-2479-Answers"
    if not (qrels_dir / QRELS_NAME).exists() and (nested / QRELS_NAME).exists():
        qrels_dir = nested
    inputs = (args.medquad, args.liveqa, args.qrels_dir, qrels_dir)
    check_output(args.output, inputs=inputs)
    check_cache_path(args.cache_dir, inputs=inputs)

    docs = load_medquad(args.medquad, "v2")
    split_queries, stats = build_dev(docs, args.liveqa, qrels_dir)
    queries = split_queries[args.split]
    experiments = set(args.experiments.split(","))
    report = {"status": "measured", "kind": "development (MedQuAD questions; LiveQA not queried)",
              "split": args.split, "k": K, "index": "answer only", "corpus_version": "v2",
              "corpus_answers": len(docs), "dev": stats, "runs": {}, "paired_vs_baseline": {}}
    runs = {}
    runs["bm25_k1_1.5_b_0.75"] = bm25_rankings(docs, queries)
    if "bm25" in experiments:
        for k1 in (0.9, 1.2, 1.5, 2.0):
            for b in (0.4, 0.6, 0.75, 0.9):
                name = f"bm25_k1_{k1}_b_{b}"
                if name not in runs:
                    runs[name] = bm25_rankings(docs, queries, k1, b)
    if experiments & {"dense", "fusion", "maxp", "rerank"}:
        runs["dense_trunc"], report["dense_trunc_embed_seconds"] = dense_rankings(docs, queries, args, False)
        runs["hybrid_rrf60"] = {q: weighted_rrf([(runs["dense_trunc"][q], 1), (runs["bm25_k1_1.5_b_0.75"][q], 1)])
                                for q in runs["dense_trunc"]}
    if "fusion" in experiments:
        for k in (10, 30, 60, 100):
            for w in (0.5, 1.0, 2.0):
                runs[f"hybrid_rrf{k}_dense_w{w}"] = {
                    q: weighted_rrf([(runs["dense_trunc"][q], w), (runs["bm25_k1_1.5_b_0.75"][q], 1)], k)
                    for q in runs["dense_trunc"]}
    if experiments & {"maxp", "rerank"}:
        runs["dense_maxp"], report["dense_maxp_embed_seconds"] = dense_rankings(docs, queries, args, True)
        runs["hybrid_rrf60_maxp"] = {q: weighted_rrf([(runs["dense_maxp"][q], 1),
                                                      (runs["bm25_k1_1.5_b_0.75"][q], 1)])
                                     for q in runs["dense_maxp"]}
    if "rerank" in experiments:
        started = time.time()
        runs[f"hybrid_rrf60_ce_rerank{args.rerank_depth}"] = cross_encoder_rerank(
            docs, queries, runs["hybrid_rrf60"], args, args.rerank_depth)
        report["rerank_seconds"] = round(time.time() - started, 1)
        report["reranker"] = {"model": args.reranker, "revision": args.reranker_revision,
                              "depth": args.rerank_depth, "license": "apache-2.0"}
    if experiments & {"dense", "fusion", "maxp", "rerank"}:
        report["encoder"] = {"model": args.model, "revision": args.model_revision,
                             "max_length": args.max_length, "license": "apache-2.0"}

    for name, rankings in runs.items():
        report["runs"][name] = score(rankings, queries, args.bootstrap)
    base = report["runs"]["bm25_k1_1.5_b_0.75"]["per_query"]
    for name, result in report["runs"].items():
        if name != "bm25_k1_1.5_b_0.75":
            report["paired_vs_baseline"][name] = paired_bootstrap_ci(
                result["per_query"], base, "ndcg_at_k", args.bootstrap)
    write_json_exclusive(args.output, report)
    print(json.dumps({"dev": stats, **{n: {"ndcg@10": round(r["mean_ndcg_at_k"], 3),
                                          "recall@10": round(r["mean_recall_at_k"], 3),
                                          "ci": [round(x, 3) for x in r["bootstrap_95ci"]["ndcg_at_k"]]}
                                      for n, r in report["runs"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
