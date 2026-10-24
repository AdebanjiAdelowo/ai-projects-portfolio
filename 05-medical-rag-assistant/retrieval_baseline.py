"""Dependency-light lexical retrieval baseline and held-out evaluation for MedQuAD.

Records are dictionaries with id, text and source_id. Queries have id, question,
relevant_ids and optionally source_id. Keep sources represented in evaluation
questions disjoint from sources used to tune retrieval hyperparameters.

This module is an offline research evaluator, not a medical advice system.
"""
from collections import Counter
import hashlib
import math
import random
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
        # Postings list: only documents sharing a query term can score above zero.
        self.postings = {}
        for index, counts in enumerate(self.term_counts):
            for term in counts:
                self.postings.setdefault(term, []).append(index)

    def search(self, query, k=5):
        if k < 1:
            raise ValueError("k must be positive")
        terms = set(tokenize(query))
        scores = {}
        for term in terms:
            idf = self.idf.get(term)
            for index in self.postings.get(term, ()):
                tf = self.term_counts[index][term]
                length = self.lengths[index]
                scores[index] = scores.get(index, 0.0) + idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.avg_length))
        ranked = [(self.documents[i]["id"], score) for i, score in scores.items() if score > 0]
        return sorted(ranked, key=lambda item: (-item[1], str(item[0])))[:k]


def relevance_of(question, min_grade=1):
    """Graded relevance {doc_id: grade}; ``relevant_ids`` means grade 1 for each."""
    if "relevance" in question:
        grades = {doc_id: int(g) for doc_id, g in question["relevance"].items()}
    else:
        grades = {doc_id: 1 for doc_id in question["relevant_ids"]}
    if not any(g >= min_grade for g in grades.values()):
        raise ValueError("Each question needs at least one relevant document ID")
    return grades


def evaluate(retriever, questions, k=5, min_grade=1):
    """Recall@k, nDCG@k and MRR@k for independently labeled relevance sets.

    Binary ``relevant_ids`` or graded ``relevance`` ({doc_id: grade}). Recall and
    MRR count documents with grade >= ``min_grade``; nDCG uses gain 2**grade - 1
    with the ideal ranking built from all judged grades.
    """
    rows = []
    for question in questions:
        grades = relevance_of(question, min_grade)
        relevant = {d for d, g in grades.items() if g >= min_grade}
        retrieved = [doc_id for doc_id, _ in retriever.search(question["question"], k)]
        hits = [int(doc_id in relevant) for doc_id in retrieved]
        recall = sum(hits) / len(relevant)
        dcg = sum((2 ** grades.get(doc_id, 0) - 1) / math.log2(rank + 2)
                  for rank, doc_id in enumerate(retrieved))
        ideal_gains = sorted((2 ** g - 1 for g in grades.values() if g > 0), reverse=True)[:k]
        ideal = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
        first = next((rank for rank, hit in enumerate(hits) if hit), None)
        rows.append({"id": question["id"], "recall_at_k": recall,
                     "ndcg_at_k": dcg / ideal if ideal else 0.0,
                     "mrr_at_k": 1 / (first + 1) if first is not None else 0.0,
                     "retrieved_ids": retrieved})

    def mean(key):
        return sum(r[key] for r in rows) / len(rows) if rows else None

    return {"status": "measured" if rows else "not_run", "k": k, "n": len(rows),
            "min_grade": min_grade,
            "mean_recall_at_k": mean("recall_at_k"), "mean_ndcg_at_k": mean("ndcg_at_k"),
            "mean_mrr_at_k": mean("mrr_at_k"), "per_query": rows}


def bootstrap_ci(values, n_resamples=2000, seed=0, alpha=0.05):
    """Percentile CI of the mean, resampling queries with replacement."""
    values = list(values)
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values)
                   for _ in range(n_resamples))
    return [means[int(alpha / 2 * (n_resamples - 1))],
            means[int(math.ceil((1 - alpha / 2) * (n_resamples - 1)))]]


def paired_bootstrap_ci(per_query_a, per_query_b, key="ndcg_at_k", n_resamples=2000, seed=0):
    """Mean and percentile CI of a minus b over the same queries ({id: row} or row lists)."""
    a = {r["id"]: r[key] for r in per_query_a}
    b = {r["id"]: r[key] for r in per_query_b}
    if a.keys() != b.keys():
        raise ValueError("Paired comparison needs the same query ids on both sides")
    diffs = [a[q] - b[q] for q in sorted(a)]
    return {"n": len(diffs), "mean_difference": sum(diffs) / len(diffs),
            "bootstrap_95ci": bootstrap_ci(diffs, n_resamples, seed)}


def question_fingerprint(text):
    return hashlib.sha256(" ".join(tokenize(text)).encode()).hexdigest()


def assert_question_disjoint(train_questions, test_questions):
    """Reject held-out questions whose normalized text also occurs in tuning data."""
    train = {question_fingerprint(q["question"]) for q in train_questions}
    overlap = [q["id"] for q in test_questions if question_fingerprint(q["question"]) in train]
    if overlap:
        raise ValueError(f"Question text leakage between tuning and held-out sets: {overlap[:10]}")


def assert_source_disjoint(train_questions, test_questions):
    train = {q["source_id"] for q in train_questions}
    test = {q["source_id"] for q in test_questions}
    overlap = train & test
    if overlap:
        raise ValueError(f"Source leakage between tuning and held-out queries: {sorted(overlap)}")
