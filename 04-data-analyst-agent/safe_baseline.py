"""Deterministic, no-code-execution baseline for CSV analysis questions.

The supported operation vocabulary is intentionally small. It does not call an
LLM, execute generated Python, evaluate expressions, or access arbitrary files.
Use as a safe baseline for held-out agent evaluation, not as an agent sandbox.

Operation spec (every other key or shape is rejected)::

    {"operation": <one of OPERATIONS>,
     "column": "<existing column>",          # all operations except row_count
     "other_column": "<existing column>",    # correlation only
     "filter": {"column": "<existing column>", "equals": <str | int | float>}}
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

OPERATIONS = ("row_count", "missing_count", "mean", "median", "sum", "min", "max",
              "std", "count_distinct", "most_frequent", "correlation")
NUMERIC_OPERATIONS = {"mean", "median", "sum", "min", "max", "std"}
MISSING_TOKENS = ["", "NA"]


class UnsupportedOperation(ValueError):
    pass


class InvalidSpec(ValueError):
    pass


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV treating only empty cells and ``NA`` as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=MISSING_TOKENS)


def _column(frame: pd.DataFrame, name) -> str:
    if not isinstance(name, str) or name not in frame.columns:
        raise InvalidSpec("Unknown column")
    return name


def validate_spec(frame: pd.DataFrame, spec) -> dict:
    """Check a spec against the schema and the frame; return a normalized copy.

    Raises ``UnsupportedOperation`` for operations outside the vocabulary and
    ``InvalidSpec`` for any other schema, column or type problem.
    """
    if not isinstance(spec, dict):
        raise InvalidSpec("Spec must be an object")
    op = spec.get("operation")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise UnsupportedOperation(f"Unsupported operation: {op!r}")
    required = (set() if op == "row_count" else
                {"column", "other_column"} if op == "correlation" else {"column"})
    keys = set(spec) - {"operation"}
    if not required <= keys or not keys <= required | {"filter"}:
        raise InvalidSpec(f"Keys for {op} must be {sorted(required)} plus optional filter")
    clean = {"operation": op}
    for key in sorted(required):
        clean[key] = _column(frame, spec[key])
    numeric = [clean[k] for k in ("column", "other_column")
               if k in clean and (op in NUMERIC_OPERATIONS or op == "correlation")]
    if any(not pd.api.types.is_numeric_dtype(frame[c]) for c in numeric):
        raise InvalidSpec("Only numeric columns are supported")
    if "filter" in spec:
        flt = spec["filter"]
        if not isinstance(flt, dict) or set(flt) != {"column", "equals"}:
            raise InvalidSpec("Filter must be {column, equals}")
        column = _column(frame, flt["column"])
        target = flt["equals"]
        if isinstance(target, bool) or not isinstance(target, (str, int, float)):
            raise InvalidSpec("Filter value must be a string or number")
        if pd.api.types.is_numeric_dtype(frame[column]) == isinstance(target, str):
            raise InvalidSpec("Filter value type does not match column type")
        clean["filter"] = {"column": column, "equals": target}
    return clean


def _native(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def execute_spec(frame: pd.DataFrame, spec) -> dict:
    """Validate and run one operation; return ``{"status": "ok", "value": ...}``."""
    spec = validate_spec(frame, spec)
    op = spec["operation"]
    if "filter" in spec:
        flt = spec["filter"]
        frame = frame[frame[flt["column"]] == flt["equals"]]
    if op == "row_count":
        return {"status": "ok", "value": int(len(frame))}
    series = frame[spec["column"]]
    if op == "missing_count":
        value = int(series.isna().sum())
    elif op == "count_distinct":
        value = int(series.nunique(dropna=True))
    elif op == "most_frequent":
        counts = series.dropna().value_counts()
        value = None if counts.empty else min(counts.index[counts == counts.max()])
    elif op == "correlation":
        value = series.corr(frame[spec["other_column"]])
    elif op == "sum":
        value = float(series.sum())
    elif op == "std":
        value = series.std(ddof=1)
    else:
        value = getattr(series, op)()
    value = _native(value)
    if isinstance(value, int) and op in NUMERIC_OPERATIONS | {"correlation"}:
        value = float(value)
    return {"status": "ok", "value": value}


def run_spec(frame: pd.DataFrame, spec) -> dict:
    """Like ``execute_spec`` but returns rejections as statuses instead of raising."""
    try:
        return execute_spec(frame, spec)
    except UnsupportedOperation:
        return {"status": "unsupported"}
    except InvalidSpec:
        return {"status": "invalid_input"}


def outcomes_match(actual: dict, expected: dict, tolerance: float = 1e-6) -> bool:
    if actual.get("status") != expected.get("status"):
        return False
    if expected["status"] != "ok":
        return True
    a, e = actual.get("value"), expected.get("value")
    if a is None or e is None:
        return a is None and e is None
    if isinstance(e, (int, float)) and isinstance(a, (int, float)):
        return math.isclose(float(e), float(a), rel_tol=tolerance, abs_tol=tolerance)
    return a == e


# Legacy interface: tasks with top-level operation keys and a numeric "expected".

def answer_question(frame: pd.DataFrame, task: dict) -> dict:
    """Return a JSON-serializable answer for an explicitly specified operation.

    Task schema: {"operation": ..., "column": "...", "other_column": "..."};
    ``id`` and ``expected`` keys are ignored.
    """
    if not isinstance(task, dict):
        raise TypeError("Task must be a dictionary")
    spec = {k: v for k, v in task.items() if k not in {"id", "expected"}}
    result = execute_spec(frame, spec)
    return {"operation": spec["operation"], "value": result["value"]}


def evaluate_tasks(frame: pd.DataFrame, tasks: list[dict], tolerance=1e-6) -> dict:
    """Compare task results to frozen expected numeric values."""
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1)")
    rows = []
    for task in tasks:
        try:
            actual = answer_question(frame, task)
            expected = task["expected"]
            observed = actual["value"]
            correct = outcomes_match({"status": "ok", "value": observed},
                                     {"status": "ok", "value": expected}, tolerance)
            rows.append({"id": task.get("id"), "correct": bool(correct),
                         "actual": observed, "error": None})
        except (ValueError, TypeError, KeyError) as exc:
            rows.append({"id": task.get("id"), "correct": False,
                         "actual": None, "error": type(exc).__name__})
    return {"count": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows)
            if rows else None, "tasks": rows}
