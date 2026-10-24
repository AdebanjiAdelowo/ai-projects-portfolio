"""Read-only SQLite execution boundary for evaluating generated SQL.

Use an isolated database connection opened in read-only mode. This guard is
defense-in-depth; it does not make untrusted SQL safe on arbitrary databases.
"""
import re
import sqlite3
from pathlib import Path

# Leading whitespace and SQL comments, then the first keyword.
_LEADING = re.compile(r"(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.DOTALL)
_FIRST_WORD = re.compile(r"[A-Za-z]+")
# Largest string/blob a query may build; stops zeroblob()/randomblob() from
# allocating hundreds of MB inside a single VM step.
MAX_VALUE_BYTES = 10_000_000


def execute_readonly(db_path, sql, params=(), max_rows=1000):
    """Return at most ``max_rows`` rows; see ``execute_readonly_checked``."""
    return execute_readonly_checked(db_path, sql, params, max_rows)[0]


def execute_readonly_checked(db_path, sql, params=(), max_rows=1000):
    """Like ``execute_readonly`` but returns ``(rows, truncated)``.

    Scoring must know when a result was cut at ``max_rows``, otherwise two
    different large results can compare equal on their first rows.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be nonempty")
    if not isinstance(max_rows, int) or not 0 < max_rows <= 10000:
        raise ValueError("max_rows must be between 1 and 10000")
    statement = sql.strip()
    first = _FIRST_WORD.match(statement, _LEADING.match(statement).end())
    if not first or first.group().lower() not in ("select", "with"):
        raise ValueError("Only SELECT or WITH queries are allowed")
    # SQLite authorizer denies writes, schema changes, attachments, and PRAGMAs,
    # including those hidden inside CTEs.
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               sqlite3.SQLITE_RECURSIVE}
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=2)
    try:
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        connection.set_authorizer(lambda action, arg1, arg2, db, trigger:
                                  sqlite3.SQLITE_OK if action in allowed
                                  else sqlite3.SQLITE_DENY)
        steps = [0]
        def limit_steps():
            steps[0] += 1000
            return int(steps[0] > 1_000_000)
        connection.set_progress_handler(limit_steps, 1000)
        cursor = connection.execute(statement, tuple(params))
        rows = cursor.fetchmany(max_rows + 1)
        return rows[:max_rows], len(rows) > max_rows
    finally:
        connection.close()
