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


# Review finding 3: the evaluator must never overwrite inputs, sources or evidence.

def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _assert_refused(completed, fragment):
    assert completed.returncode != 0, completed.stdout
    assert fragment in completed.stderr, completed.stderr


@pytest.mark.parametrize("target", ["task", "csv"])
def test_refuses_synthetic_inputs_and_leaves_bytes_unchanged(tmp_path, target):
    task_path, csv_path = make_project(tmp_path)
    victim = task_path if target == "task" else csv_path
    victim_copy = victim.with_suffix(victim.suffix + ".json") if target == "csv" else victim
    before = _digest(victim)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", victim_copy)
    assert completed.returncode != 0
    assert _digest(victim) == before
    assert not (tmp_path / "data" / "weather.csv.json").exists()


@pytest.mark.parametrize("relative", [
    "tasks/dev_tasks.json", "tasks/heldout_tasks.json",
    "results/heldout_nl_rules.json", "results/dev_operation.json",
    "pyproject.toml", "evaluate.py", "safe_baseline.py",
])
def test_refuses_frozen_tasks_sources_and_existing_evidence(tmp_path, relative):
    task_path, _ = make_project(tmp_path)
    victim = ROOT / relative
    before = _digest(victim)
    completed = run_cli("--tasks", task_path, "--layer", "nl", "--output", victim)
    assert completed.returncode != 0
    assert _digest(victim) == before


@pytest.mark.parametrize("relative", ["data/new_result.json", "tasks/new_result.json",
                                      "tests/new_result.json", "DATA/new_result.json"])
def test_refuses_new_files_in_protected_directories(tmp_path, relative):
    task_path, _ = make_project(tmp_path)
    target = ROOT / relative
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", target)
    _assert_refused(completed, "protected directory")
    assert not target.exists()


def test_refuses_symlink_alias_to_input(tmp_path):
    task_path, csv_path = make_project(tmp_path)
    (tmp_path / "out").mkdir()
    alias = tmp_path / "out" / "result.json"
    alias.symlink_to(csv_path)
    before = _digest(csv_path)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", alias)
    _assert_refused(completed, "symlink")
    assert _digest(csv_path) == before


def test_refuses_symlink_alias_to_frozen_task_file(tmp_path):
    task_path, _ = make_project(tmp_path)
    frozen = ROOT / "tasks" / "heldout_tasks.json"
    alias = tmp_path / "alias.json"
    alias.symlink_to(frozen)
    before = _digest(frozen)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", alias)
    _assert_refused(completed, "symlink")
    assert _digest(frozen) == before


def test_refuses_dangling_symlink(tmp_path):
    task_path, _ = make_project(tmp_path)
    target = tmp_path / "data" / "planted.json"
    alias = tmp_path / "result.json"
    alias.symlink_to(target)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", alias)
    _assert_refused(completed, "symlink")
    assert not target.exists()


def test_refuses_directory_symlink_into_dataset_directory(tmp_path):
    task_path, csv_path = make_project(tmp_path)
    (tmp_path / "alias_dir").symlink_to(tmp_path / "data", target_is_directory=True)
    target = tmp_path / "alias_dir" / "new.json"
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", target)
    _assert_refused(completed, "protected directory")
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["weather.csv"]


def test_refuses_dot_dot_path_to_input(tmp_path):
    task_path, csv_path = make_project(tmp_path)
    (tmp_path / "out").mkdir()
    target = tmp_path / "out" / ".." / "tasks" / "tasks.json"
    before = _digest(task_path)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", target)
    _assert_refused(completed, "existing file")
    assert _digest(task_path) == before


def test_refuses_hard_link_to_input(tmp_path):
    task_path, csv_path = make_project(tmp_path)
    link = tmp_path / "hard.json"
    link.hardlink_to(csv_path)
    before = _digest(csv_path)
    completed = run_cli("--tasks", task_path, "--layer", "operation", "--output", link)
    _assert_refused(completed, "existing file")
    assert _digest(csv_path) == before


def test_output_validated_before_dataset_or_model_load(tmp_path):
    # Bad dataset and bad output together: the output error is reported first,
    # and the LLM path exits without loading a model.
    task_path, _ = make_project(tmp_path, csv_bytes=b"changed\n")
    completed = run_cli("--tasks", task_path, "--layer", "nl", "--parser", "llm",
                        "--output", ROOT / "tasks" / "dev_tasks.json")
    _assert_refused(completed, "existing file")
    assert "does not match" not in completed.stderr


def test_new_results_are_labelled_post_review(tmp_path):
    task_path, _ = make_project(tmp_path)
    output = tmp_path / "result.json"
    assert run_cli("--tasks", task_path, "--layer", "operation",
                   "--output", output).returncode == 0
    assert json.loads(output.read_text())["evidence_label"] == evaluate.EVIDENCE_LABEL
    assert run_cli("--tasks", task_path, "--layer", "operation",
                   "--output", output).returncode != 0  # never overwritten
