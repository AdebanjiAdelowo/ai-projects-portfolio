"""Dependency-light lexical retrieval baseline and held-out evaluation for MedQuAD.

Records are dictionaries with id, text and source_id. Queries have id, question,
relevant_ids and optionally source_id. Keep sources represented in evaluation
questions disjoint from sources used to tune retrieval hyperparameters.

This module is an offline research evaluator, not a medical advice system.
"""
from collections import Counter
import math
import re


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = list(documents)
        ids = [d["id"] for d in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Document IDs must be unique")
        self.term_counts = [Counter(tokenize(d["text"])) for d in self.documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 1
        df = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {term: math.log(1 + (len(ids) - count + 0.5) / (count + 0.5))
                    for term, count in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k=5):
        if k < 1:
            raise ValueError("k must be positive")
        terms = set(tokenize(query))
        ranked = []
        for doc, counts, length in zip(self.documents, self.term_counts, self.lengths):
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * length / self.avg_length))
            if score > 0:
                ranked.append((doc["id"], score))
        return sorted(ranked, key=lambda item: (-item[1], str(item[0])))[:k]


def evaluate(retriever, questions, k=5):
    """Recall@k and nDCG@k for independently labeled relevance sets."""
    rows = []
    for question in questions:
        relevant = set(question["relevant_ids"])
        if not relevant:
            raise ValueError("Each question needs at least one relevant document ID")
        retrieved = [doc_id for doc_id, _ in retriever.search(question["question"], k)]
        hits = [int(doc_id in relevant) for doc_id in retrieved]
        recall = sum(hits) / len(relevant)
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
        rows.append({"id": question["id"], "recall_at_k": recall,
                     "ndcg_at_k": dcg / ideal, "retrieved_ids": retrieved})
    return {"status": "measured" if rows else "not_run", "k": k, "n": len(rows),
            "mean_recall_at_k": sum(r["recall_at_k"] for r in rows) / len(rows) if rows else None,
            "mean_ndcg_at_k": sum(r["ndcg_at_k"] for r in rows) / len(rows) if rows else None,
            "per_query": rows}


def assert_source_disjoint(train_questions, test_questions):
    train = {q["source_id"] for q in train_questions}
    test = {q["source_id"] for q in test_questions}
    overlap = train & test
    if overlap:
        raise ValueError(f"Source leakage between tuning and held-out queries: {sorted(overlap)}")
