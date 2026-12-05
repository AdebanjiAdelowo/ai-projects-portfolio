"""Development split stays away from LiveQA test topics and judged answers (no download)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("medquad_dev_eval", ROOT / "scripts" / "medquad_dev_eval.py")
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


def doc(i, focus, qtype, answer):
    return {"id": f"GARD_{i:07d}_Sec1.txt", "source_id": "GARD", "question": f"What is {focus} ?",
            "answer": answer, "focus": focus, "qtype": qtype}


def make_data(tmp_path, docs):
    liveqa = tmp_path / "LiveQA" / "TestDataset"
    liveqa.mkdir(parents=True)
    (liveqa / "TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml").write_text(
        '<?xml version="1.0"?><Set><NLM-QUESTION qid="TQ1"><Original-Question><SUBJECT>a</SUBJECT>'
        "<MESSAGE>b</MESSAGE></Original-Question><ANNOTATIONS>"
        '<FOCUS fid="F1">Noonan syndrome</FOCUS></ANNOTATIONS></NLM-QUESTION></Set>')
    qrels = tmp_path / "qrels"
    qrels.mkdir()
    (qrels / dev.QRELS_NAME).write_text("1 4-Excellent GARD_0000001_Sec1.txt\n")
    import csv
    with (qrels / dev.ANSWERS_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["AnswerID", "Answer"])
        writer.writerow(["GARD_0000001_Sec1.txt",
                         f"Question: q\nURL: u\nAnswer: {docs['GARD_0000001_Sec1.txt']['answer']}"])
    return tmp_path / "LiveQA", qrels


def test_dev_split_excludes_judged_and_liveqa_foci(tmp_path):
    rows = [doc(1, "asthma", "information", "Asthma narrows airways."),
            doc(2, "noonan syndrome", "inheritance", "Noonan syndrome is autosomal dominant."),
            doc(3, "Noonan Syndrome 1", "symptoms", "Short stature."),
            *[doc(10 + i, f"condition {i}", "treatment", f"Treat condition {i} with rest.") for i in range(20)]]
    docs = {d["id"]: d for d in rows}
    liveqa, qrels = make_data(tmp_path, docs)
    queries, stats = dev.build_dev(docs, liveqa, qrels, per_split=50)
    assert stats["excluded_groups"] == {"judged": 1, "liveqa_focus": 2}
    groups = {name: {tuple(q["group"]) for q in qs} for name, qs in queries.items()}
    assert not groups["select"] & groups["confirm"]
    used = {d for qs in queries.values() for q in qs for d in q["relevance"]}
    assert not used & {"GARD_0000001_Sec1.txt", "GARD_0000002_Sec1.txt", "GARD_0000003_Sec1.txt"}
    assert sum(len(qs) for qs in queries.values()) == 20
    # Deterministic for a fixed seed.
    again, _ = dev.build_dev(docs, liveqa, qrels, per_split=50)
    assert [q["id"] for q in again["select"]] == [q["id"] for q in queries["select"]]


def test_weighted_rrf_and_chunking():
    assert dev.weighted_rrf([(["a", "b"], 1), (["b", "a"], 1)])[0] == "a"   # tie broken by id
    assert dev.weighted_rrf([(["a", "b"], 1), (["b", "a"], 3)])[0] == "b"

    class Words:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

        def decode(self, ids):
            return " ".join(ids)

    text = " ".join(str(i) for i in range(10))
    chunks = dev.chunk_texts(Words(), text, max_length=6, stride=2)   # windows of 4 words
    assert chunks[0] == "0 1 2 3" and chunks[-1] == "6 7 8 9"
    assert all(len(c.split()) == 4 for c in chunks)
    assert dev.chunk_texts(Words(), "short text", max_length=6, stride=2) == ["short text"]
