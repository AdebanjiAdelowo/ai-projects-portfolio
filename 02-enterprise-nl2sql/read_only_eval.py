"""Read-only SQLite execution boundary for evaluating generated SQL.

Use an isolated database connection opened in read-only mode. This guard is
defense-in-depth; it does not make untrusted SQL safe on arbitrary databases.
"""
import sqlite3
from pathlib import Path


def execute_readonly(db_path, sql, params=(), max_rows=1000):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be nonempty")
    if not isinstance(max_rows, int) or not 0 < max_rows <= 10000:
        raise ValueError("max_rows must be between 1 and 10000")
    statement = sql.strip()
    if not statement.lower().startswith(("select ", "with ", "select\n", "with\n")):
        raise ValueError("Only SELECT or WITH queries are allowed")
    # SQLite authorizer denies writes, schema changes, attachments, and PRAGMAs,
    # including those hidden inside CTEs.
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               sqlite3.SQLITE_RECURSIVE}
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=2)
    try:
        connection.set_authorizer(lambda action, arg1, arg2, db, trigger:
                                  sqlite3.SQLITE_OK if action in allowed
                                  else sqlite3.SQLITE_DENY)
        steps = [0]
        def limit_steps():
            steps[0] += 1000
            return int(steps[0] > 1_000_000)
        connection.set_progress_handler(limit_steps, 1000)
        cursor = connection.execute(statement, tuple(params))
        return cursor.fetchmany(max_rows + 1)[:max_rows]
    finally:
        connection.close()
