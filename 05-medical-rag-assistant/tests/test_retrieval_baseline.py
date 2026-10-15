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
