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


@pytest.mark.parametrize("text, expected", [
    ("SELECT COUNT(*) FROM Track;", "SELECT COUNT(*) FROM Track"),
    ("```sql\nSELECT Name FROM Genre\n```", "SELECT Name FROM Genre"),
    ("Here you go:\nSELECT 'a;b' FROM t; SELECT 2", "SELECT 'a;b' FROM t"),
    ("NO_SQL", None),
    ("  NO_SQL.  The schema has no salary column.", None),
    ("DELETE FROM Invoice WHERE InvoiceId IN (SELECT 1);", "DELETE FROM Invoice WHERE InvoiceId IN (SELECT 1)"),
    ("WITH c AS (SELECT 1) SELECT * FROM c", "WITH c AS (SELECT 1) SELECT * FROM c"),
    ("", None),
])
def test_extract_sql(text, expected):
    assert gp.extract_sql(text) == expected


def test_decoding_is_greedy_and_cpu_only():
    assert gp.DECODING["temperature"] == 0 and gp.DECODING["top_k"] == 1
    assert gp.DECODING["num_gpu"] == 0


def frozen(tmp_path, **overrides):
    manifest = json.loads(gp.HELDOUT_MANIFEST.read_text())
    config = {"status": "frozen", "model": "m", "model_digest": "sha-abc", "variant": "schema",
              "decoding": gp.DECODING, "prompt_sha256": gp.sha256_bytes(gp.SYSTEM.encode()),
              "heldout_questions_sha256": manifest["questions"]["sha256"], **overrides}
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
])
def test_frozen_config_rejects_drift(tmp_path, overrides, client, message):
    with pytest.raises(ValueError, match=message):
        gp.load_frozen_config(frozen(tmp_path, **overrides), client)


def test_committed_frozen_config_matches_code_if_present():
    path = ROOT / "configs" / "frozen_generation_v1.json"
    if not path.exists():
        pytest.skip("not frozen yet")
    config = json.loads(path.read_text())
    assert config["status"] == "frozen"
    assert config["prompt_sha256"] == gp.sha256_bytes(gp.SYSTEM.encode())
    assert config["decoding"] == gp.DECODING
    assert config["variant"] in gp.VARIANTS
