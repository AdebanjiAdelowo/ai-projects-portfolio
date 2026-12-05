"""Corpus id collisions, paired bootstrap and pool-bias diagnostics (no download)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retrieval_baseline import paired_bootstrap_ci  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = _load("run_liveqa_eval")
diag = _load("liveqa_diagnostics")


def write_doc(path, doc_id, pairs):
    qa = "".join(f'<QAPair pid="{pid}"><Question qtype="information">{q}</Question>'
                 f"<Answer>{a}</Answer></QAPair>" for pid, q, a in pairs)
    path.write_text(f'<?xml version="1.0"?><Document id="{doc_id}" source="CancerGov">'
                    f"<Focus>x</Focus><QAPairs>{qa}</QAPairs></Document>")


def test_colliding_document_ids_keep_every_answer(tmp_path):
    folder = tmp_path / "1_CancerGov_QA"
    folder.mkdir()
    # Two files declare the same document id, as 0000013_2.xml and 0000013_2_1.xml do.
    write_doc(folder / "0000013_2.xml", "0000013_2", [(1, "What is A ?", "A is a neoplasm.")])
    write_doc(folder / "0000013_2_1.xml", "0000013_2", [(1, "What is B ?", "B is a leukemia.")])
    v1 = ev.load_medquad(tmp_path, "v1")
    v2 = ev.load_medquad(tmp_path, "v2")
    assert len(v1) == 1 and v1["CancerGov_0000013_2_Sec1.txt"]["answer"] == "B is a leukemia."
    assert len(v2) == 2
    assert v2["CancerGov_0000013_2_Sec1.txt"]["answer"] == "A is a neoplasm."  # qrels-style id kept
    assert v2["CancerGov_0000013_2_1_Sec1.txt"]["answer"] == "B is a leukemia."


def test_paired_bootstrap_matches_mean_difference():
    a = [{"id": q, "ndcg_at_k": v} for q, v in [("q1", 0.5), ("q2", 0.9), ("q3", 0.1)]]
    b = [{"id": q, "ndcg_at_k": v} for q, v in [("q3", 0.1), ("q1", 0.2), ("q2", 0.6)]]
    out = paired_bootstrap_ci(a, b, n_resamples=200)
    assert out["n"] == 3 and out["mean_difference"] == pytest.approx(0.2)
    low, high = out["bootstrap_95ci"]
    assert low <= 0.2 <= high
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b[:2])


def test_condensed_and_duplicate_credit_ndcg():
    docs = {d: {"answer": text} for d, text in [
        ("judged_good", "Iron treats anemia."), ("twin", "Iron  treats anemia!"),
        ("unjudged", "Something else."), ("judged_bad", "Gout is unrelated.")]}
    grades = {"judged_good": 3, "judged_bad": 0}
    ranking = ["unjudged", "twin", "judged_bad", "judged_good"]
    assert diag.ndcg(ranking, grades) < 1.0
    # Condensed list drops unjudged answers, so the judged ones move up.
    condensed = [d for d in ranking if d in grades]
    assert diag.ndcg(condensed, grades) == pytest.approx(1 / __import__("math").log2(3))
    extended = diag.duplicate_grades(grades, docs)
    assert extended["twin"] == 3 and "unjudged" not in extended
    assert diag.first_correct_rank(ranking, grades) == 4
    assert diag.first_correct_rank(ranking, extended) == 2
    assert diag.bucket(None) == ">1000" and diag.bucket(1) == "1" and diag.bucket(7) == "2-10"


def test_rerank_reorders_head_only_and_is_deterministic():
    rr = _load("rerank_liveqa_eval")
    texts = {"a": "x", "b": "xx", "c": "xxx", "d": "xxxx"}

    def scorer(query, batch):  # longer text scores higher; "b" and "c" tie on purpose
        return [len(t) if t != "xxx" else 2 for t in batch]

    assert rr.rerank("q", ["a", "b", "c", "d"], texts.get, scorer, depth=3) == ["b", "c", "a", "d"]
    assert rr.rerank("q", [], texts.get, scorer) == []
    assert rr.RERANK_DEPTH == 50 and rr.RERANKER_REVISION.startswith("233902d")
