"""Miniature MedQuAD/LiveQA fixtures for the external evaluation script (no download)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_liveqa_eval", ROOT / "scripts" / "run_liveqa_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def medquad_xml(source, doc_id, pairs):
    qa = "".join(f'<QAPair pid="{pid}"><Question qid="{doc_id}-{pid}">{q}</Question>'
                 f"<Answer>{a}</Answer></QAPair>" for pid, q, a in pairs)
    return (f'<?xml version="1.0"?><Document id="{doc_id}" source="{source}">'
            f"<Focus>x</Focus><QAPairs>{qa}</QAPairs></Document>")


@pytest.fixture
def data(tmp_path):
    medquad = tmp_path / "MedQuAD"
    (medquad / "2_GARD_QA").mkdir(parents=True)
    (medquad / "8_NHLBI_QA_XML").mkdir(parents=True)
    (medquad / "2_GARD_QA" / "0000001.xml").write_text(medquad_xml("GARD", "0000001", [
        (1, "What is asthma ?", "Asthma is a disease of the airways causing wheezing."),
        (2, "What causes gout ?", "Gout is caused by uric acid crystals in joints."),
        (3, "What is (are) migraine ?", "Migraine is a headache disorder."),
    ]))
    # Section numbers in the qrels disagree with the XML pid order for this source.
    (medquad / "8_NHLBI_QA_XML" / "0000009.xml").write_text(medquad_xml("NHLBI", "0000009", [
        (1, "Who is at risk for anemia ?", "Risk factors for anemia include blood loss."),
        (2, "What are the treatments for anemia ?", "Anemia is treated with iron supplements."),
    ]))
    liveqa = tmp_path / "LiveQA" / "TestDataset"
    liveqa.mkdir(parents=True)
    items = "".join(
        f'<NLM-QUESTION qid="TQ{n}"><Original-Question><SUBJECT>{s}</SUBJECT>'
        f"<MESSAGE>{m}</MESSAGE></Original-Question><NLM-Summary>{summary}</NLM-Summary></NLM-QUESTION>"
        for n, s, m, summary in [(1, "asthma", "my child is wheezing, is it asthma", "What is asthma?"),
                                 (2, "anemia", "how do you treat anemia", "How is anemia treated?")])
    (liveqa / "TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml").write_text(
        f'<?xml version="1.0"?><Set>{items}</Set>')
    qrels = tmp_path / "qrels"
    qrels.mkdir()
    (qrels / ev.QRELS_NAME).write_text("\n".join([
        "1 4-Excellent GARD_0000001_Sec1.txt",
        "1 1-Incorrect GARD_0000001_Sec2.txt",
        "1 2-Related ADAM_0000005_Sec1.txt",
        "2 3-Incomplete NHLBI_0000009_Sec1.txt",   # really pid 2 (treatment)
        "2 2-Related NHLBI_0000009_Sec1.txt",      # same pair judged twice, differently
        "2 1-Incorrect GARD_0000001_Sec3.txt",
    ]) + "\n")
    answers = {
        "GARD_0000001_Sec1.txt": ("What is asthma ?", "Asthma is a disease of the airways causing wheezing."),
        "GARD_0000001_Sec2.txt": ("What causes gout ?", "Gout is caused by uric acid crystals in joints."),
        "GARD_0000001_Sec3.txt": ("What is migraine ?", "Migraine is a headache disorder."),
        "NHLBI_0000009_Sec1.txt": ("How to treat anemia ?", "Anemia is treated with iron supplements."),
        "ADAM_0000005_Sec1.txt": ("What is wheezing ?", "Wheezing is a whistling breath sound."),
    }
    import csv
    with (qrels / ev.ANSWERS_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["AnswerID", "Answer"])
        for answer_id, (q, a) in answers.items():
            writer.writerow([answer_id, f"Question: {q}\nURL: https://example.org\nAnswer: {a})"])
    return medquad, tmp_path / "LiveQA", qrels


def test_conflicting_judgments_follow_policy(data):
    _, _, qrels_dir = data
    high, stats = ev.load_qrels(qrels_dir / ev.QRELS_NAME, "max")
    low, _ = ev.load_qrels(qrels_dir / ev.QRELS_NAME, "min")
    assert stats["conflicting_pairs"] == 1 and stats["lines"] == 6 and stats["pairs"] == 5
    assert high["TQ2"]["NHLBI_0000009_Sec1.txt"] == 2 and low["TQ2"]["NHLBI_0000009_Sec1.txt"] == 1


def test_open_and_pool_protocols(data):
    report = ev.run(*data, n_resamples=50, conflict_policy="max")
    mapping = report["data"]["judged_answer_mapping_to_open_corpus"]
    assert mapping["matched_by_id"] == 3
    assert mapping["remapped_by_text"] == 1          # NHLBI Sec1 -> pid 2 by text
    assert mapping["source_not_in_open_corpus"] == 1  # ADAM answers are not redistributed
    assert report["data"]["open_questions_with_correct_answer_in_corpus"] == 2
    assert report["data"]["exact_question_overlap_with_medquad"]["original"] == 0
    for protocol in ("open", "pool"):
        for result in report[protocol].values():
            assert 0 <= result["mean_ndcg_at_k"] <= 1 and result["n"] >= 1
    # With the strict policy TQ2's only correct answer drops to "Related".
    strict = ev.run(*data, n_resamples=50, conflict_policy="min")
    assert strict["data"]["open_questions_with_correct_answer_in_corpus"] == 1


def test_wrong_id_mapping_is_detected(data):
    medquad, _, _ = data
    xml = medquad / "2_GARD_QA" / "0000001.xml"
    xml.write_text(xml.read_text().replace("airways causing wheezing", "kidneys"))
    report = ev.run(*data, n_resamples=10)
    assert report["data"]["judged_answer_mapping_to_open_corpus"].get("unmatched") == 1


def test_cli(data, tmp_path):
    import subprocess
    medquad, liveqa, qrels = data
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_liveqa_eval.py"), "--medquad",
                    str(medquad), "--liveqa", str(liveqa), "--qrels-dir", str(qrels),
                    "--bootstrap", "20", "--output", str(out)], check=True, capture_output=True)
    assert json.loads(out.read_text())["status"] == "measured"


def _dense():
    script_spec = importlib.util.spec_from_file_location(
        "dense_liveqa_eval", ROOT / "scripts" / "dense_liveqa_eval.py")
    module = importlib.util.module_from_spec(script_spec)
    script_spec.loader.exec_module(module)
    return module


def test_reciprocal_rank_fusion():
    dense = _dense()
    fused = dense.rrf(["a", "b", "c"], ["c", "a", "d"])
    assert fused[0] == "a"            # ranks 1 and 2 beat ranks 3 and 1
    assert fused.index("c") < fused.index("b") < fused.index("d")
    assert dense.rrf(["x"], []) == ["x"]


def test_precomputed_rankings_score_like_bm25(data):
    dense = _dense()
    bench = ev.build_benchmark(*data)
    rankings = {q: sorted(j, key=lambda a: -j[a]) for q, j in bench["open_questions"].items()}
    result = dense.score_rankings(rankings, bench["questions"], bench["open_questions"])
    assert result["mean_ndcg_at_k"] == pytest.approx(1.0)  # ideal order => nDCG 1
