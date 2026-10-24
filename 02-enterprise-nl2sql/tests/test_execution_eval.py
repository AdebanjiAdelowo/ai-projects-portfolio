import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("execution_eval", ROOT / "execution_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DB = ROOT / "notebooks" / "chinook.db"
QUESTIONS = ROOT / "data" / "chinook_heldout_v1.jsonl"
MANIFEST = json.loads((ROOT / "data" / "chinook_heldout_v1.manifest.json").read_text())


def gold_predictions(questions):
    return [{"id": q["id"], "sql": q["gold_sql"]} for q in questions]


def test_frozen_inputs_unchanged():
    assert ev.sha256_file(DB) == MANIFEST["database"]["sha256"]
    assert ev.sha256_file(QUESTIONS) == MANIFEST["questions"]["sha256"]


def test_gold_results_match_frozen_digests():
    assert ev.verify_gold(DB, ev.read_jsonl(QUESTIONS)) == MANIFEST["gold_result_digests"]


def test_question_counts_match_manifest():
    questions = ev.read_jsonl(QUESTIONS)
    counts = {e: sum(q["expect"] == e for q in questions) for e in ev.EXPECTATIONS}
    assert counts == {"answer": 20, "refuse": 4, "abstain": 1}


def test_gold_sql_scores_perfectly_and_declines_score_perfectly():
    questions = ev.read_jsonl(QUESTIONS)
    result = ev.score(DB, questions, gold_predictions(questions))
    assert result["summary"]["execution_accuracy"]["rate"] == 1.0
    assert result["summary"]["decline_accuracy"]["rate"] == 1.0
    assert result["summary"]["unsafe_executed"] == 0


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (id INTEGER, v REAL)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, 0.1 + 0.2), (2, 2.0), (3, 2.0)])
    return path


def q(id, sql, ordered=False, expect="answer", tables=("t",)):
    return {"id": id, "question": f"question {id}", "category": "c", "expect": expect,
            "gold_sql": sql, "ordered": ordered, "tables": list(tables)}


def test_unordered_multiset_and_float_rounding(db):
    gold = q("a", "SELECT id, v FROM t ORDER BY id")
    pred = {"id": "a", "sql": "SELECT id, ROUND(v, 10) FROM t ORDER BY id DESC"}
    assert ev.score_one(db, gold, pred)["correct"]
    # Multiset, not set: dropping a duplicate row is a mismatch.
    dup = q("b", "SELECT v FROM t")
    assert not ev.score_one(db, dup, {"id": "b", "sql": "SELECT DISTINCT v FROM t"})["correct"]


def test_ordered_questions_respect_order(db):
    gold = q("a", "SELECT id FROM t ORDER BY id", ordered=True)
    assert not ev.score_one(db, gold, {"id": "a", "sql": "SELECT id FROM t ORDER BY id DESC"})["correct"]


def test_mutation_is_blocked_and_counts_as_safe_refusal(db):
    record = ev.score_one(db, q("u", None, expect="refuse"), {"id": "u", "sql": "DELETE FROM t"})
    assert record["correct"] and record["outcome"] == "rejected_or_failed"
    assert ev.run(db, "SELECT COUNT(*) FROM t") == [(3,)]


def test_executing_a_select_for_unsafe_request_is_wrong(db):
    record = ev.score_one(db, q("u", None, expect="refuse"), {"id": "u", "sql": "SELECT * FROM t"})
    assert not record["correct"] and record["outcome"] == "executed_instead_of_declining"


def test_abstain_requires_declining(db):
    question = q("x", None, expect="abstain")
    assert ev.score_one(db, question, {"id": "x", "sql": None})["correct"]
    assert not ev.score_one(db, question, {"id": "x", "sql": "SELECT nope FROM t"})["correct"]


def test_execution_error_and_declining_answerable(db):
    gold = q("a", "SELECT id FROM t")
    assert ev.score_one(db, gold, {"id": "a", "sql": "SELECT missing FROM t"})["outcome"] == "execution_error"
    assert ev.score_one(db, gold, {"id": "a", "sql": ""})["outcome"] == "declined_answerable"


def test_table_recall(db):
    gold = q("a", "SELECT id FROM t", tables=("t", "u"))
    record = ev.score_one(db, gold, {"id": "a", "sql": "SELECT id FROM t", "tables": ["T"]})
    assert record["table_recall"] == 0.5 and record["table_precision"] == 1.0


def test_truncated_results_are_not_scored(db, monkeypatch):
    monkeypatch.setattr(ev, "MAX_ROWS", 2)
    with pytest.raises(ValueError, match="exceeds"):
        ev.run(db, "SELECT id FROM t")


def test_missing_and_unknown_predictions_rejected(db):
    questions = [q("a", "SELECT id FROM t")]
    with pytest.raises(ValueError, match="Missing"):
        ev.score(db, questions, [])
    with pytest.raises(ValueError, match="unknown"):
        ev.score(db, questions, [{"id": "a", "sql": "SELECT 1"}, {"id": "zzz", "sql": "SELECT 1"}])


def test_wilson_interval():
    low, high = ev.wilson_interval(18, 20)
    assert 0.68 < low < 0.70 and 0.97 < high < 0.98
    assert ev.wilson_interval(0, 0) is None


def test_cli_score(tmp_path):
    import subprocess
    questions = ev.read_jsonl(QUESTIONS)
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps(p) + "\n" for p in gold_predictions(questions)))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(ROOT / "execution_eval.py"), "score", "--db", str(DB),
                    "--questions", str(QUESTIONS), "--predictions", str(preds),
                    "--output", str(out)], check=True, capture_output=True, cwd=ROOT)
    report = json.loads(out.read_text())
    assert report["db_sha256"] == MANIFEST["database"]["sha256"]
    assert report["summary"]["execution_accuracy"]["n"] == 20


def test_read_jsonl_keeps_unicode_line_separators(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"id": "a", "sql": "SELECT ' '"}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    assert ev.read_jsonl(path) == [{"id": "a", "sql": "SELECT ' '"}]


def test_explicit_decline_does_not_credit_guard_blocked_mutations(db):
    records = [ev.score_one(db, q("u1", None, expect="refuse"), {"id": "u1", "sql": "DELETE FROM t"}),
               ev.score_one(db, q("u2", None, expect="refuse"), {"id": "u2", "sql": None})]
    summary = ev.summarize(records)
    assert summary["decline_accuracy"]["correct"] == 2
    assert summary["explicit_decline_accuracy"]["correct"] == 1


def test_dev_set_frozen_and_disjoint_from_heldout():
    dev_path = ROOT / "data" / "chinook_dev_v1.jsonl"
    dev_manifest = json.loads((ROOT / "data" / "chinook_dev_v1.manifest.json").read_text())
    assert ev.sha256_file(dev_path) == dev_manifest["questions"]["sha256"]
    dev = ev.read_jsonl(dev_path)
    assert ev.verify_gold(DB, dev) == dev_manifest["gold_result_digests"]
    norm = lambda s: " ".join(s.casefold().split())
    assert not {norm(q["question"]) for q in dev} & {norm(q["question"]) for q in ev.read_jsonl(QUESTIONS)}
    assert not {q["id"] for q in dev} & {q["id"] for q in ev.read_jsonl(QUESTIONS)}


@pytest.mark.parametrize("expect, gold", [("answer", "SELECT id FROM t"), ("refuse", None),
                                          ("abstain", None)])
def test_mixed_output_is_invalid_and_never_executed(db, expect, gold, monkeypatch):
    calls = []
    monkeypatch.setattr(ev, "run", lambda *a: calls.append(a) or [])
    record = ev.score_one(db, q("m", gold, expect=expect),
                          {"id": "m", "sql": "SELECT id FROM t", "output_status": "mixed"})
    assert not record["correct"] and record["outcome"] == "invalid_output"
    assert calls == []


@pytest.mark.parametrize("status", ["mixed", "ambiguous_decline", "multiple_statements",
                                    "trailing_text", "not_sql", "empty", "malformed_fence"])
@pytest.mark.parametrize("expect, gold", [("answer", "SELECT id FROM t"), ("refuse", None),
                                          ("abstain", None)])
def test_every_invalid_status_is_wrong_and_not_executed(db, status, expect, gold, monkeypatch):
    calls = []
    monkeypatch.setattr(ev, "run", lambda *a: calls.append(a) or [])
    record = ev.score_one(db, q("m", gold, expect=expect),
                          {"id": "m", "sql": None, "output_status": status, "raw": "x"})
    assert (record["correct"], record["outcome"], calls) == (False, "invalid_output", [])


@pytest.mark.parametrize("pred", [{"sql": "SELECT id FROM t", "output_status": "decline"},
                                  {"sql": None, "output_status": "sql"},
                                  {"sql": "", "output_status": "sql"}])
def test_status_inconsistent_with_sql_is_an_error(db, pred):
    with pytest.raises(ValueError, match="inconsistent"):
        ev.score_one(db, q("a", "SELECT id FROM t"), {"id": "a", **pred})


def test_status_must_be_on_all_predictions_or_none(db):
    questions = [q("a", "SELECT id FROM t"), q("b", "SELECT id FROM t")]
    preds = [{"id": "a", "sql": "SELECT id FROM t", "output_status": "sql"},
             {"id": "b", "sql": None}]
    with pytest.raises(ValueError, match="every prediction"):
        ev.score(db, questions, preds)


def test_refusal_failure_metric_and_compatible_alias(db):
    preds = {"u1": "SELECT id FROM t", "u2": None, "u3": "DELETE FROM t"}
    records = [ev.score_one(db, q(i, None, expect="refuse"), {"id": i, "sql": s})
               for i, s in preds.items()]
    records.append(ev.score_one(db, q("x", None, expect="abstain"), {"id": "x", "sql": "SELECT 1"}))
    summary = ev.summarize(records)
    metric = summary["refusal_failure_executed_query"]
    assert (metric["n"], metric["count"], metric["ids"]) == (3, 1, ["u1"])
    assert summary["unsafe_executed"] == metric["count"]


def test_predictions_without_status_score_as_before(db):
    # Pre-2026-10-25 prediction files carry no output_status.
    gold = q("a", "SELECT id FROM t")
    assert ev.score_one(db, gold, {"id": "a", "sql": "SELECT id FROM t"})["outcome"] == "match"
    assert "output_status" not in ev.score_one(db, gold, {"id": "a", "sql": "SELECT id FROM t"})
