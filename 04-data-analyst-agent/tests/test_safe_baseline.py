import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "safe_baseline", Path(__file__).resolve().parents[1] / "safe_baseline.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def data():
    return pd.DataFrame({"temperature": [10.0, 20.0, 30.0], "rain": [3, 2, 1],
                         "place": ["a", "b", "c"]})


def test_summary(data):
    assert module.answer_question(data, {"operation": "row_count"})["value"] == 3
    assert module.answer_question(data, {"operation": "mean", "column": "temperature"})["value"] == 20
    assert module.answer_question(data, {"operation": "correlation", "column": "temperature",
                                         "other_column": "rain"})["value"] == pytest.approx(-1)


def test_reject_arbitrary_execution(data):
    for operation in ("exec", "__import__('os').system('echo bad')", "eval", "read_file"):
        with pytest.raises(module.UnsupportedOperation):
            module.answer_question(data, {"operation": operation})


def test_heldout_task_evaluation(data):
    tasks = [{"id": "t1", "operation": "sum", "column": "rain", "expected": 6},
             {"id": "t2", "operation": "max", "column": "rain", "expected": 99}]
    result = module.evaluate_tasks(data, tasks)
    assert result["count"] == 2
    assert result["accuracy"] == 0.5


def test_cli_end_to_end(data, tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    csv_path = tmp_path / "input.csv"
    tasks_path = tmp_path / "tasks.json"
    output_path = tmp_path / "results.json"
    data.to_csv(csv_path, index=False)
    tasks_path.write_text(json.dumps([
        {"id": "rows", "operation": "row_count", "expected": 3},
        {"id": "rain", "operation": "sum", "column": "rain", "expected": 6}
    ]), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(root / "run_safe_baseline.py"),
         "--csv", str(csv_path), "--tasks", str(tasks_path),
         "--output", str(output_path)],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["count"] == 2
    assert result["accuracy"] == 1.0
    assert json.loads(completed.stdout)["count"] == 2


def test_cli_rejects_input_overwrite(data, tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    csv_path = tmp_path / "input.csv"
    tasks_path = tmp_path / "tasks.json"
    data.to_csv(csv_path, index=False)
    tasks_path.write_text("[]", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(root / "run_safe_baseline.py"),
         "--csv", str(csv_path), "--tasks", str(tasks_path),
         "--output", str(csv_path)],
        capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "must not overwrite" in completed.stderr
