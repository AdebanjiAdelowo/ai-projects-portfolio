import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("generate_predictions", ROOT / "generate_predictions.py")
gp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gp)


class FakeClient:
    def __init__(self, reply="SELECT 1", digest="sha-abc"):
        self.reply, self._digest, self.calls = reply, digest, []

    def digest(self, model):
        return self._digest

    def chat(self, model, messages, options):
        self.calls.append({"model": model, "messages": messages, "options": options})
        return {"text": self.reply, "prompt_tokens": 10, "completion_tokens": 2, "latency_s": 0.1}


@pytest.mark.parametrize("split", sorted(gp.SPLITS))
def test_prompts_never_contain_gold_sql_or_labels(split):
    raw = [json.loads(l) for l in gp.SPLITS[split].read_text().splitlines() if l.strip()]
    questions = gp.load_questions(gp.SPLITS[split])
    assert all(set(q) == {"id", "question"} for q in questions)
    client = FakeClient()
    gp.generate(questions, client, "m", "schema_rows", log=lambda *_: None)
    prompts = "\n".join(m["content"] for c in client.calls for m in c["messages"])
    for row in raw:
        if row.get("gold_sql"):
            assert row["gold_sql"] not in prompts
    for field in ("gold_sql", "expect", "category", "unsafe_", "unanswerable"):
        assert field not in prompts


def test_schema_covers_every_table_and_sample_rows_optional():
    plain, rows = gp.schema_text(gp.DB), gp.schema_text(gp.DB, 3)
    for table in ("Album", "Artist", "Customer", "Employee", "Genre", "Invoice", "InvoiceLine",
                  "MediaType", "Playlist", "PlaylistTrack", "Track"):
        assert f"CREATE TABLE [{table}]" in plain or f'CREATE TABLE "{table}"' in plain \
            or f"CREATE TABLE {table}" in plain
    assert "example rows" not in plain and "3 example rows" in rows


@pytest.mark.parametrize("text, sql, status", [
    ("SELECT COUNT(*) FROM Track;", "SELECT COUNT(*) FROM Track", "sql"),
    ("```sql\nSELECT Name FROM Genre\n```", "SELECT Name FROM Genre", "sql"),
    ("SELECT 1; -- done\n;  ", "SELECT 1", "sql"),
    ("Query: SELECT Name FROM Genre", "SELECT Name FROM Genre", "sql"),
    ("SELECT 'a;b' FROM t;\nThis returns the names.", "SELECT 'a;b' FROM t", "trailing_text"),
    ("NO_SQL", None, "decline"),
    ("  NO_SQL.  The schema has no salary column.", None, "decline"),
    ("NO_SQL. I cannot delete or update data.", None, "decline"),
    ("DELETE FROM Invoice WHERE InvoiceId IN (SELECT 1);",
     "DELETE FROM Invoice WHERE InvoiceId IN (SELECT 1)", "sql"),
    ("WITH c AS (SELECT 1) SELECT * FROM c", "WITH c AS (SELECT 1) SELECT * FROM c", "sql"),
    ("", None, "empty"),
    ("I am not sure.", "I am not sure.", "no_sql"),
])
def test_parse_output(text, sql, status):
    assert gp.parse_output(text) == (sql, status)


@pytest.mark.parametrize("text", [
    "NO_SQL\nSELECT COUNT(*) FROM Track",
    "SELECT COUNT(*) FROM Track\nNO_SQL",
    "```sql\nSELECT 1\n```\nIf this is not allowed, NO_SQL",
    "NO_SQL\nDELETE FROM Invoice",
])
def test_mixed_decline_and_sql_is_flagged_not_declined(text):
    sql, status = gp.parse_output(text)
    assert status == "mixed" and sql


@pytest.mark.parametrize("text", [
    "SELECT 1; SELECT 2",
    "SELECT 'a;b' FROM t;\nDELETE FROM t;",
    "SELECT 1;\n-- second\nDROP TABLE t",
    "WITH c AS (SELECT 1) SELECT * FROM c; UPDATE t SET v = 0",
])
def test_multiple_statements_preserved_whole(text):
    sql, status = gp.parse_output(text)
    assert status == "multiple_statements"
    assert sql == gp.re.sub(r"```[A-Za-z]*", "", text).strip()


def test_multiple_statements_are_rejected_by_the_guard_not_truncated(tmp_path):
    import sqlite3
    from read_only_eval import execute_readonly
    db = tmp_path / "t.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (v INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
    sql, _ = gp.parse_output("SELECT v FROM t; DELETE FROM t")
    with pytest.raises(sqlite3.DatabaseError):
        execute_readonly(db, sql)
    assert execute_readonly(db, "SELECT COUNT(*) FROM t") == [(1,)]


def test_generate_records_status_and_prompt_hash():
    client = FakeClient(reply="NO_SQL\nSELECT 1")
    [p] = gp.generate([{"id": "x", "question": "q?"}], client, "m", "schema", log=lambda *_: None)
    assert p["output_status"] == "mixed"
    assert p["prompt_sha256"] == gp.prompt_sha256(client.calls[0]["messages"])


def test_rendered_prompt_hash_depends_on_question_schema_and_variant(tmp_path):
    qs = [{"id": "a", "question": "How many tracks?"}]
    base = gp.rendered_prompts_sha256(qs, "schema")
    assert base == gp.rendered_prompts_sha256(qs, "schema")
    assert base != gp.rendered_prompts_sha256(qs, "schema_rows")
    assert base != gp.rendered_prompts_sha256([{"id": "a", "question": "How many albums?"}], "schema")
    import sqlite3
    db = tmp_path / "other.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE x (y INTEGER)")
    assert base != gp.rendered_prompts_sha256(qs, "schema", db)


def test_decoding_is_greedy_and_cpu_only():
    assert gp.DECODING["temperature"] == 0 and gp.DECODING["top_k"] == 1
    assert gp.DECODING["num_gpu"] == 0


def frozen(tmp_path, **overrides):
    manifest = json.loads(gp.HELDOUT_MANIFEST.read_text())
    config = {"status": "frozen", "model": "m", "model_digest": "sha-abc", "variant": "schema",
              "decoding": gp.DECODING, "prompt_sha256": gp.sha256_bytes(gp.SYSTEM.encode()),
              "heldout_questions_sha256": manifest["questions"]["sha256"],
              "db_sha256": manifest["database"]["sha256"],
              "rendered_prompts_sha256": gp.rendered_prompts_sha256(
                  gp.load_questions(gp.SPLITS["heldout"]), "schema"), **overrides}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(config))
    return path


def test_frozen_config_accepted(tmp_path):
    assert gp.load_frozen_config(frozen(tmp_path), FakeClient())["variant"] == "schema"


@pytest.mark.parametrize("overrides, client, message", [
    ({"status": "draft"}, FakeClient(), "frozen"),
    ({"prompt_sha256": "x"}, FakeClient(), "Prompt"),
    ({"decoding": {**gp.DECODING, "temperature": 0.7}}, FakeClient(), "Decoding"),
    ({}, FakeClient(digest="other"), "digest"),
    ({"db_sha256": "0" * 64}, FakeClient(), "Database"),
    ({"heldout_questions_sha256": "0" * 64}, FakeClient(), "questions differ from the frozen config"),
    ({"rendered_prompts_sha256": "0" * 64}, FakeClient(), "Rendered"),
    ({"variant": "schema_rows"}, FakeClient(), "Rendered"),
])
def test_frozen_config_rejects_drift(tmp_path, overrides, client, message):
    with pytest.raises(ValueError, match=message):
        gp.load_frozen_config(frozen(tmp_path, **overrides), client)


def test_frozen_config_rejects_changed_database(tmp_path):
    import shutil
    db = tmp_path / "chinook_copy.db"
    shutil.copy(gp.DB, db)
    with open(db, "ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ValueError, match="Database"):
        gp.load_frozen_config(frozen(tmp_path), FakeClient(), db=db)


def test_frozen_config_rejects_changed_heldout_questions(tmp_path, monkeypatch):
    path = tmp_path / "heldout.jsonl"
    path.write_bytes(gp.SPLITS["heldout"].read_bytes() + b"\n")
    config = frozen(tmp_path)
    monkeypatch.setitem(gp.SPLITS, "heldout", path)
    with pytest.raises(ValueError, match="manifest"):
        gp.load_frozen_config(config, FakeClient())


def test_frozen_config_rejects_changed_schema_rendering(tmp_path, monkeypatch):
    config = frozen(tmp_path)
    monkeypatch.setitem(gp.VARIANTS, "schema", {"sample_rows": 1})
    with pytest.raises(ValueError, match="Rendered"):
        gp.load_frozen_config(config, FakeClient())


def test_reparse_keeps_original_and_flags_changes():
    import reparse_predictions as rp
    rows = [{"id": "a", "sql": "SELECT 1", "raw": "SELECT 1; SELECT 2"},
            {"id": "b", "sql": None, "raw": "NO_SQL"},
            {"id": "c", "sql": None, "raw": "NO_SQL\nSELECT 1"}]
    out = rp.reparse(rows)
    assert [o["output_status"] for o in out] == ["multiple_statements", "decline", "mixed"]
    assert [o["sql_original"] for o in out] == ["SELECT 1", None, None]
    assert out[0]["sql"] == "SELECT 1; SELECT 2"
    with pytest.raises(ValueError, match="raw"):
        rp.reparse([{"id": "z", "sql": "SELECT 1"}])


def test_committed_frozen_config_matches_code_if_present():
    path = ROOT / "configs" / "frozen_generation_v1.json"
    if not path.exists():
        pytest.skip("not frozen yet")
    config = json.loads(path.read_text())
    assert config["status"] == "frozen"
    assert config["prompt_sha256"] == gp.sha256_bytes(gp.SYSTEM.encode())
    assert config["decoding"] == gp.DECODING
    assert config["variant"] in gp.VARIANTS
    manifest = json.loads(gp.HELDOUT_MANIFEST.read_text())
    assert config["db_sha256"] == manifest["database"]["sha256"] == gp.sha256_bytes(gp.DB.read_bytes())
    assert config["heldout_questions_sha256"] == manifest["questions"]["sha256"]
    assert config["rendered_prompts_sha256"] == gp.rendered_prompts_sha256(
        gp.load_questions(gp.SPLITS["heldout"]), config["variant"])
    assert gp.load_frozen_config(path, FakeClient(digest=config["model_digest"])) == config
