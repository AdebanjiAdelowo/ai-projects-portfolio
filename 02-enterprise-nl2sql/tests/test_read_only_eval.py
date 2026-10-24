import importlib.util
from pathlib import Path
import sqlite3
import pytest

spec = importlib.util.spec_from_file_location(
    "read_only_eval", Path(__file__).resolve().parents[1] / "read_only_eval.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (id INTEGER, value TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, "a"), (2, "b")])
    return path


def test_select_and_parameters(db):
    assert module.execute_readonly(db, "SELECT value FROM t WHERE id = ?", (2,)) == [("b",)]


def test_cte(db):
    assert module.execute_readonly(db, "WITH c AS (SELECT id FROM t) SELECT COUNT(*) FROM c") == [(2,)]


@pytest.mark.parametrize("sql", [
    "DELETE FROM t", "DROP TABLE t", "PRAGMA user_version",
    "ATTACH DATABASE ':memory:' AS other", "SELECT * FROM t; DELETE FROM t",
    "WITH c AS (DELETE FROM t RETURNING id) SELECT * FROM c",
])
def test_reject_mutation(db, sql):
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        module.execute_readonly(db, sql)


def test_table_unchanged(db):
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        module.execute_readonly(db, "UPDATE t SET value='bad'")
    assert module.execute_readonly(db, "SELECT COUNT(*) FROM t") == [(2,)]


@pytest.mark.parametrize("sql", [
    "SELECT\tid FROM t", "-- comment\nSELECT id FROM t",
    "/* note */ select id FROM t", "  WITH c AS (SELECT id FROM t) SELECT id FROM c",
])
def test_valid_reads_with_leading_whitespace_or_comments(db, sql):
    assert sorted(module.execute_readonly(db, sql)) == [(1,), (2,)]


@pytest.mark.parametrize("sql", [
    "-- SELECT\nDELETE FROM t", "/* SELECT */ DROP TABLE t", "SELECTX 1", "selection", "(",
])
def test_comment_or_prefix_tricks_rejected(db, sql):
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        module.execute_readonly(db, sql)
    assert module.execute_readonly(db, "SELECT COUNT(*) FROM t") == [(2,)]


@pytest.mark.parametrize("sql", ["SELECT zeroblob(500000000)", "SELECT randomblob(50000000)"])
def test_large_allocations_rejected(db, sql):
    with pytest.raises(sqlite3.DatabaseError):
        module.execute_readonly(db, sql)
