"""Offline tests for evaluator input integrity and output safety (synthetic data)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate  # noqa: E402

CSV = b"city,month,temperature_c\nRome,1,10.5\nRome,2,\nOslo,1,-4.0\nLima,2,22.0\n"


def make_project(tmp_path, csv_bytes=CSV, sha=None, drop_sha=False):
    """Synthetic project: tmp/tasks/tasks.json referencing tmp/data/weather.csv."""
    (tmp_path / "data").mkdir()
    (tmp_path / "tasks").mkdir()
    csv_path = tmp_path / "data" / "weather.csv"
    csv_path.write_bytes(csv_bytes)
    dataset = {"file": "data/weather.csv",
               "sha256": sha or hashlib.sha256(CSV).hexdigest()}
    if drop_sha:
        del dataset["sha256"]
    tasks = [
        {"id": "s1", "category": "numeric", "question": "How many rows are there?",
         "gold": {"operation": "row_count"}, "expected": {"status": "ok", "value": 4}},
        {"id": "s2", "category": "missing", "question": "How many missing temperature values?",
         "gold": {"operation": "missing_count", "column": "temperature_c"},
         "expected": {"status": "ok", "value": 1}},
        {"id": "s3", "category": "unsupported", "question": "Plot temperature",
         "gold": None, "expected": {"status": "unsupported"}},
    ]
    task_path = tmp_path / "tasks" / "tasks.json"
    task_path.write_text(json.dumps({"split": "synthetic", "dataset": dataset,
                                     "tasks": tasks}), encoding="utf-8")
    return task_path, csv_path


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "evaluate.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


# Review finding 2: dataset bytes must match the recorded SHA-256 before scoring.

def test_matching_checksum_loads(tmp_path):
    task_path, _ = make_project(tmp_path)
    payload, frame = evaluate.load_tasks(task_path)
    assert len(frame) == 4 and payload["split"] == "synthetic"


def test_modified_dataset_is_rejected(tmp_path):
    task_path, _ = make_project(tmp_path, csv_bytes=CSV.replace(b"22.0", b"23.0"))
    with pytest.raises(evaluate.DatasetIntegrityError, match="does not match"):
        evaluate.load_tasks(task_path)


@pytest.mark.parametrize("kwargs", [{"drop_sha": True}, {"sha": "abc123"},
                                    {"sha": "A" * 64}])
def test_missing_or_malformed_checksum_is_rejected(tmp_path, kwargs):
    task_path, _ = make_project(tmp_path, **kwargs)
    with pytest.raises(evaluate.DatasetIntegrityError, match="missing or malformed"):
        evaluate.load_tasks(task_path)


def test_missing_dataset_is_rejected(tmp_path):
    task_path, csv_path = make_project(tmp_path)
    csv_path.unlink()
    with pytest.raises(evaluate.DatasetIntegrityError, match="not found"):
        evaluate.load_tasks(task_path)


def test_cli_scores_verified_synthetic_tasks(tmp_path):
    task_path, _ = make_project(tmp_path)
    output = tmp_path / "out" / "result.json"
    completed = run_cli("--tasks", task_path, "--layer", "nl", "--output", output)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["end_to_end_accuracy"] == 1.0
    assert result["dataset"]["verified_sha256"] is True


def test_cli_refuses_modified_dataset_and_writes_nothing(tmp_path):
    task_path, _ = make_project(tmp_path, csv_bytes=CSV + b"Rome,3,1.0\n")
    output = tmp_path / "out" / "result.json"
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", output)
    assert completed.returncode != 0
    assert "does not match" in completed.stderr
    assert not output.exists()
