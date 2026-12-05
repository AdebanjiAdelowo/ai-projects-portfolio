"""Offline tests for the operation schema, executor and independent checker."""
import ast
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _load("safe_baseline", ROOT / "safe_baseline.py")
checker = _load("independent_check", ROOT / "tasks/independent_check.py")

CSV = """city,month,temperature_c,rain_mm,station
Rome,1,10.5,3,a
Rome,2,,5,b
Oslo,1,-4.0,NA,a
Oslo,2,-2.5,7,
Lima,1,22.0,0,c
Lima,2,22.0,1,c
"""


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "weather.csv"
    path.write_text(CSV, encoding="utf-8")
    return path


@pytest.fixture
def frame(csv_path):
    return baseline.load_csv(csv_path)


SPECS = [
    {"operation": "row_count"},
    {"operation": "row_count", "filter": {"column": "city", "equals": "Oslo"}},
    {"operation": "row_count", "filter": {"column": "month", "equals": 2}},
    {"operation": "row_count", "filter": {"column": "city", "equals": "Paris"}},
    {"operation": "missing_count", "column": "temperature_c"},
    {"operation": "missing_count", "column": "station"},
    {"operation": "mean", "column": "temperature_c"},
    {"operation": "mean", "column": "rain_mm", "filter": {"column": "city", "equals": "Oslo"}},
    {"operation": "mean", "column": "rain_mm", "filter": {"column": "city", "equals": "Paris"}},
    {"operation": "median", "column": "temperature_c"},
    {"operation": "sum", "column": "rain_mm"},
    {"operation": "sum", "column": "rain_mm", "filter": {"column": "city", "equals": "Paris"}},
    {"operation": "min", "column": "temperature_c"},
    {"operation": "max", "column": "rain_mm", "filter": {"column": "month", "equals": 1}},
    {"operation": "std", "column": "temperature_c"},
    {"operation": "std", "column": "temperature_c", "filter": {"column": "station", "equals": "b"}},
    {"operation": "count_distinct", "column": "temperature_c"},
    {"operation": "count_distinct", "column": "station"},
    {"operation": "most_frequent", "column": "station"},
    {"operation": "most_frequent", "column": "temperature_c"},
    {"operation": "most_frequent", "column": "city"},
    {"operation": "correlation", "column": "temperature_c", "other_column": "rain_mm"},
    # rejections
    {"operation": "mean", "column": "city"},
    {"operation": "mean", "column": "wind"},
    {"operation": "correlation", "column": "city", "other_column": "rain_mm"},
    {"operation": "correlation", "column": "rain_mm"},
    {"operation": "mean", "column": "rain_mm", "extra": 1},
    {"operation": "sum", "column": "rain_mm", "other_column": "month"},
    {"operation": "row_count", "filter": {"column": "month", "equals": "2"}},
    {"operation": "row_count", "filter": {"column": "city", "equals": 2}},
    {"operation": "row_count", "filter": {"column": "month", "equals": True}},
    {"operation": "row_count", "filter": {"column": "month", "equals": [1]}},
    {"operation": "row_count", "filter": {"column": "month"}},
    {"operation": "mean", "column": ["rain_mm"]},
    {"operation": "exec", "code": "print(1)"},
    {"operation": None},
    "row_count",
]


@pytest.mark.parametrize("spec", SPECS, ids=[str(i) for i in range(len(SPECS))])
def test_executor_agrees_with_independent_checker(frame, csv_path, spec):
    columns, rows = checker.load(csv_path)
    expected = checker.expected_for(columns, rows, spec)
    actual = baseline.run_spec(frame, spec)
    assert baseline.outcomes_match(actual, expected, tolerance=1e-9), (actual, expected)
    json.dumps(actual, allow_nan=False)


def test_missing_and_empty_semantics(frame):
    run = baseline.run_spec
    assert run(frame, {"operation": "missing_count", "column": "temperature_c"})["value"] == 1
    empty = {"column": "city", "equals": "Paris"}
    assert run(frame, {"operation": "mean", "column": "rain_mm", "filter": empty})["value"] is None
    assert run(frame, {"operation": "sum", "column": "rain_mm", "filter": empty})["value"] == 0.0
    assert run(frame, {"operation": "most_frequent", "column": "city"})["value"] == "Lima"


def test_rejection_statuses(frame):
    assert baseline.run_spec(frame, {"operation": "eval"}) == {"status": "unsupported"}
    assert baseline.run_spec(frame, {"operation": "mean", "column": "city"}) == {
        "status": "invalid_input"}
    with pytest.raises(baseline.UnsupportedOperation):
        baseline.execute_spec(frame, {"operation": "__import__('os')"})


def test_only_empty_and_na_are_missing(tmp_path):
    path = tmp_path / "tokens.csv"
    path.write_text("name,value\nnull,1\nNone,2\nNA,3\n,4\n", encoding="utf-8")
    frame = baseline.load_csv(path)
    assert baseline.run_spec(frame, {"operation": "missing_count", "column": "name"})["value"] == 2


FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "system", "popen",
                   "query", "getattr"}
FORBIDDEN_MODULES = {"subprocess", "pickle", "marshal", "importlib", "ctypes"}


@pytest.mark.parametrize("name", ["nl_parser.py", "llm_parser.py", "evaluate.py"])
def test_no_dynamic_code_execution(name):
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            assert called not in FORBIDDEN_CALLS, f"{name} calls {called}"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not {n.split(".")[0] for n in names} & FORBIDDEN_MODULES, name


def test_executor_dispatch_is_restricted_to_reductions():
    """safe_baseline uses getattr only for whitelisted Series reductions."""
    source = (ROOT / "safe_baseline.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name)]
    assert not [c for c in calls if c.func.id in {"eval", "exec", "compile", "__import__"}]
    assert source.count("getattr(") == 1
    assert {"mean", "median", "min", "max"} <= set(baseline.OPERATIONS)
