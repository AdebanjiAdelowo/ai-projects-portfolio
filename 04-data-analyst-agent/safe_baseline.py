"""Deterministic, no-code-execution baseline for CSV analysis questions.

The supported operation vocabulary is intentionally small. It does not call an
LLM, execute generated Python, evaluate expressions, or access arbitrary files.
Use as a safe baseline for held-out agent evaluation, not as an agent sandbox.
"""
from __future__ import annotations

import math
import pandas as pd


class UnsupportedOperation(ValueError):
    pass


def answer_question(frame: pd.DataFrame, task: dict) -> dict:
    """Return a JSON-serializable answer for an explicitly specified operation.

    Task schema: {"operation": "row_count|mean|sum|min|max|correlation",
                  "column": "...", "other_column": "..."}.
    """
    if not isinstance(task, dict):
        raise TypeError("Task must be a dictionary")
    op = task.get("operation")
    if op == "row_count":
        return {"operation": op, "value": int(len(frame))}
    allowed = {"mean", "sum", "min", "max", "correlation"}
    if op not in allowed:
        raise UnsupportedOperation(f"Unsupported operation: {op!r}")
    column = task.get("column")
    if not isinstance(column, str) or column not in frame.columns:
        raise ValueError("Unknown column")
    if not pd.api.types.is_numeric_dtype(frame[column]):
        raise ValueError("Only numeric columns are supported")
    if op == "correlation":
        other = task.get("other_column")
        if not isinstance(other, str) or other not in frame.columns:
            raise ValueError("Unknown second column")
        if not pd.api.types.is_numeric_dtype(frame[other]):
            raise ValueError("Only numeric columns are supported")
        value = frame[column].corr(frame[other])
    else:
        value = getattr(frame[column], op)()
    if pd.isna(value) or not math.isfinite(float(value)):
        return {"operation": op, "value": None}
    return {"operation": op, "value": float(value)}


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
            correct = ((expected is None and observed is None) or
                       (expected is not None and observed is not None and
                        math.isclose(float(expected), float(observed),
                                     rel_tol=tolerance, abs_tol=tolerance)))
            rows.append({"id": task.get("id"), "correct": bool(correct),
                         "actual": observed, "error": None})
        except (ValueError, TypeError, KeyError, UnsupportedOperation) as exc:
            rows.append({"id": task.get("id"), "correct": False,
                         "actual": None, "error": type(exc).__name__})
    return {"count": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows)
            if rows else None, "tasks": rows}
