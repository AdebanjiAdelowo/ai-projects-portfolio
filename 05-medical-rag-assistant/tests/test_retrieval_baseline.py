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
