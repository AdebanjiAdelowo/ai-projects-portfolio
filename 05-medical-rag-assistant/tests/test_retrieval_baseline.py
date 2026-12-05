import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "retrieval_baseline", Path(__file__).resolve().parents[1] / "retrieval_baseline.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.fixture
def corpus():
    return [
        {"id": "a", "text": "Hypertension means elevated blood pressure.", "source_id": "source_a"},
        {"id": "b", "text": "Asthma can cause wheezing and shortness of breath.", "source_id": "source_b"},
        {"id": "c", "text": "Vitamin deficiency may cause fatigue.", "source_id": "source_c"},
    ]


def test_retrieval_and_metrics(corpus):
    bm25 = mod.BM25(corpus)
    assert bm25.search("asthma wheezing", 1)[0][0] == "b"
    scores = mod.evaluate(bm25, [{"id": "q1", "question": "asthma wheezing",
                                   "relevant_ids": ["b"]}], k=1)
    assert scores["mean_recall_at_k"] == 1
    assert scores["mean_ndcg_at_k"] == 1


def test_no_match_returns_no_evidence(corpus):
    assert mod.BM25(corpus).search("xyzunseenword", 3) == []


def test_source_overlap_is_rejected():
    with pytest.raises(ValueError, match="leakage"):
        mod.assert_source_disjoint([{"source_id": "A"}], [{"source_id": "A"}])


def test_empty_relevance_is_invalid(corpus):
    with pytest.raises(ValueError):
        mod.evaluate(mod.BM25(corpus), [{"id": "q", "question": "x", "relevant_ids": []}])


def test_cli_with_frozen_relevance(corpus, tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    docs = tmp_path / "documents.json"
    queries = tmp_path / "questions.json"
    output = tmp_path / "scores.json"
    docs.write_text(json.dumps(corpus), encoding="utf-8")
    queries.write_text(json.dumps([
        {"id": "q1", "question": "asthma wheezing",
         "relevant_ids": ["b"], "source_id": "heldout"}
    ]), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(root / "run_retrieval_baseline.py"),
         "--documents", str(docs), "--questions", str(queries),
         "--k", "1", "--output", str(output)],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["n"] == 1
    assert result["mean_recall_at_k"] == 1.0
    assert result["mean_ndcg_at_k"] == 1.0


def test_cli_rejects_source_leakage(corpus, tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    docs = tmp_path / "documents.json"
    queries = tmp_path / "questions.json"
    tuning = tmp_path / "tuning.json"
    output = tmp_path / "scores.json"
    docs.write_text(json.dumps(corpus), encoding="utf-8")
    queries.write_text(json.dumps([
        {"id": "q1", "question": "asthma", "relevant_ids": ["b"], "source_id": "same"}
    ]), encoding="utf-8")
    tuning.write_text(json.dumps([{"source_id": "same"}]), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(root / "run_retrieval_baseline.py"),
         "--documents", str(docs), "--questions", str(queries),
         "--tuning-questions", str(tuning), "--output", str(output)],
        capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "Source leakage" in completed.stderr
    assert not output.exists()


def test_graded_ndcg_and_mrr(corpus):
    bm25 = mod.BM25(corpus)
    # "b" is retrieved first. Grades: b=1 (partially relevant), c=3 (best), not retrieved.
    question = {"id": "q", "question": "asthma wheezing", "relevance": {"b": 1, "c": 3}}
    row = mod.evaluate(bm25, [question], k=1, min_grade=1)["per_query"][0]
    assert row["mrr_at_k"] == 1.0
    assert row["ndcg_at_k"] == pytest.approx((2 ** 1 - 1) / (2 ** 3 - 1))
    strict = mod.evaluate(bm25, [question], k=1, min_grade=2)["per_query"][0]
    assert strict["recall_at_k"] == 0 and strict["mrr_at_k"] == 0


def test_graded_question_needs_a_relevant_document(corpus):
    with pytest.raises(ValueError):
        mod.evaluate(mod.BM25(corpus), [{"id": "q", "question": "x", "relevance": {"a": 1}}],
                     min_grade=2)


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    values = [0.0, 0.5, 1.0, 1.0, 0.25]
    low, high = mod.bootstrap_ci(values, n_resamples=500, seed=3)
    assert low <= sum(values) / len(values) <= high
    assert mod.bootstrap_ci(values, n_resamples=500, seed=3) == [low, high]
    assert mod.bootstrap_ci([]) is None


def test_question_text_leakage_rejected():
    with pytest.raises(ValueError, match="Question text leakage"):
        mod.assert_question_disjoint([{"question": "What causes Asthma?"}],
                                     [{"id": "t", "question": "what causes asthma"}])
    mod.assert_question_disjoint([{"question": "a"}], [{"id": "t", "question": "b"}])


def test_inverted_index_matches_exhaustive_scoring(corpus):
    bm25 = mod.BM25(corpus * 1 + [{"id": "d", "text": "asthma asthma blood", "source_id": "s"}])
    ranked = bm25.search("asthma blood pressure", 10)
    assert [doc for doc, _ in ranked] == sorted(
        [doc for doc, _ in ranked], key=lambda d: -dict(ranked)[d])
    assert {doc for doc, _ in ranked} == {"a", "b", "d"}
