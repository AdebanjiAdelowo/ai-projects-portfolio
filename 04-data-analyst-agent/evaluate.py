"""Score the safe baseline on frozen task sets, CPU only, no code execution.

Two layers are reported separately:

* operation: gold operation specs -> ``safe_baseline.run_spec`` -> compared with
  the independent reference answers. Measures executor correctness only.
* nl: question text -> parser (rules or a cached LLM restricted to the
  operation schema) -> ``run_spec``. Reports parse accuracy on answerable
  questions, rejection accuracy on invalid/unsupported ones, end-to-end
  accuracy and a failure taxonomy.

    uv run python evaluate.py --split dev --layer operation
    uv run python evaluate.py --split dev --layer nl --parser rules

The dataset bytes are hashed and compared with the task file's SHA-256 before
anything is scored. The output path is validated before any data or model is
loaded: it must be a new ``.json`` file outside the input, source and test
directories, must not be a symlink, and is created exclusively.

Results written after the 2026-10-25 review carry ``evidence_label``; the
held-out set had already been inspected, so they are not blind evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from safe_baseline import load_csv, outcomes_match, run_spec

ROOT = Path(__file__).resolve().parent
TASK_FILES = {"dev": ROOT / "tasks/dev_tasks.json", "heldout": ROOT / "tasks/heldout_tasks.json"}
EVIDENCE_LABEL = "post-review (held-out already inspected)"
POST_REVIEW_DIR = ROOT / "results" / "post_review"
PROTECTED_DIRS = [ROOT / name for name in ("data", "tasks", "tests", "notebooks", ".venv")]


class UnsafeOutputError(ValueError):
    pass


def _inside(path: Path, directory: Path) -> bool:
    # casefold: the default macOS filesystem is case-insensitive.
    p, d = str(path).casefold(), str(directory.resolve()).casefold()
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


def validate_output(output: Path, task_path: Path) -> Path:
    """Reject destinations that could alias inputs, sources or existing evidence.

    Runs before the dataset or any model is loaded. Existing files are never
    replaced (this also covers hard links and every existing result), symlinks
    are refused even when dangling, and resolved paths inside protected
    directories (data, tasks, tests, notebooks, the custom task file's and its
    dataset's directories) are refused.
    """
    output = Path(output)
    if output.suffix.lower() != ".json":
        raise UnsafeOutputError(f"{output}: output must be a .json file")
    if output.is_symlink():
        raise UnsafeOutputError(f"{output}: output must not be a symlink")
    resolved = output.resolve()
    if os.path.lexists(output) or os.path.lexists(resolved):
        raise UnsafeOutputError(f"{output}: refusing to overwrite an existing file")
    protected = list(PROTECTED_DIRS)
    task_path = Path(task_path).resolve()
    protected.append(task_path.parent)
    try:
        payload = json.loads(task_path.read_text(encoding="utf-8"))
        protected.append(dataset_path(task_path, payload).parent)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass  # load_tasks reports unreadable task files after this check
    for directory in protected:
        if _inside(resolved, directory):
            raise UnsafeOutputError(f"{output}: inside protected directory {directory}")
    return resolved


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)  # O_CREAT | O_EXCL: fails on any existing path or symlink
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class DatasetIntegrityError(ValueError):
    pass


def dataset_path(task_path: Path, payload: dict) -> Path:
    """Dataset paths in task files are relative to the project root (tasks/..)."""
    return Path(task_path).resolve().parent.parent / payload["dataset"]["file"]


def load_tasks(task_path: Path) -> tuple[dict, object]:
    """Load a task file and its dataset, verifying the dataset's SHA-256 first.

    The CSV is parsed from the same bytes that were hashed.
    """
    payload = json.loads(Path(task_path).read_text(encoding="utf-8"))
    expected = payload.get("dataset", {}).get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise DatasetIntegrityError(f"{task_path}: dataset.sha256 is missing or malformed")
    path = dataset_path(task_path, payload)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise DatasetIntegrityError(
            f"{path}: dataset not found; run fetch_data.py") from None
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise DatasetIntegrityError(
            f"{path}: SHA-256 {actual} does not match task file {expected}")
    return payload, load_csv(io.BytesIO(data))


def specs_equal(a, b) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, dict) or isinstance(y, dict):
            if not specs_equal(x, y):
                return False
        elif (isinstance(x, (int, float)) and isinstance(y, (int, float))
              and not isinstance(x, bool) and not isinstance(y, bool)):
            if not math.isclose(x, y):
                return False
        elif x != y:
            return False
    return True


def failure_type(actual: dict, expected: dict) -> str | None:
    if outcomes_match(actual, expected):
        return None
    got, want = actual["status"], expected["status"]
    if want == "ok":
        return "wrong_value" if got == "ok" else "false_rejection"
    if got == "ok":
        return "answered_unanswerable"
    return "wrong_rejection_type"


def evaluate_operation(payload, frame) -> dict:
    rows = []
    for task in payload["tasks"]:
        actual = run_spec(frame, task["gold"]) if task["gold"] is not None else None
        if actual is None:  # no spec exists for out-of-scope questions
            continue
        rows.append({"id": task["id"], "category": task["category"],
                     "expected": task["expected"], "actual": actual,
                     "correct": outcomes_match(actual, task["expected"])})
    return {"layer": "operation", "count": len(rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "by_category": _by_category(rows), "tasks": rows}


def evaluate_nl(payload, frame, parse, exclude: set[str]) -> dict:
    rows = []
    for task in payload["tasks"]:
        if task["question"] is None or task["id"] in exclude:
            continue
        start = time.perf_counter()
        parsed = parse(frame, task["question"])
        latency = time.perf_counter() - start
        if "spec" in parsed:
            actual = run_spec(frame, parsed["spec"])
        else:
            actual = {"status": parsed["reject"]}
        answerable = task["expected"]["status"] == "ok"
        row = {"id": task["id"], "category": task["category"], "question": task["question"],
               "gold": task["gold"], "parsed": parsed, "expected": task["expected"],
               "actual": actual, "correct": outcomes_match(actual, task["expected"]),
               "failure": failure_type(actual, task["expected"]),
               "latency_s": round(latency, 4)}
        if answerable:
            row["parse_correct"] = specs_equal(parsed.get("spec"), task["gold"])
        rows.append(row)
    answerable = [r for r in rows if "parse_correct" in r]
    rejecting = [r for r in rows if "parse_correct" not in r]
    return {
        "layer": "nl", "count": len(rows),
        "end_to_end_accuracy": sum(r["correct"] for r in rows) / len(rows),
        "parse_accuracy_answerable": (sum(r["parse_correct"] for r in answerable)
                                      / len(answerable)) if answerable else None,
        "answer_accuracy_answerable": (sum(r["correct"] for r in answerable)
                                       / len(answerable)) if answerable else None,
        "rejection_accuracy": (sum(r["correct"] for r in rejecting) / len(rejecting))
        if rejecting else None,
        "answered_unanswerable": sum(r["failure"] == "answered_unanswerable" for r in rows),
        "schema_violations": sum(r["actual"]["status"] == "schema_violation" for r in rows),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        "by_category": _by_category(rows),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 4),
        "tasks": rows,
    }


def _by_category(rows) -> dict:
    out = {}
    for row in rows:
        stats = out.setdefault(row["category"], {"count": 0, "correct": 0})
        stats["count"] += 1
        stats["correct"] += int(row["correct"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", choices=sorted(TASK_FILES))
    source.add_argument("--tasks", type=Path, help="custom task file (e.g. synthetic tests)")
    parser.add_argument("--layer", choices=["operation", "nl"], required=True)
    parser.add_argument("--parser", choices=["rules", "llm"], default="rules")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    task_path = TASK_FILES[args.split] if args.split else args.tasks
    default_name = (f"{args.split or Path(args.tasks).stem}_{args.layer}"
                    + (f"_{args.parser}" if args.layer == "nl" else "") + ".json")
    try:
        output = validate_output(args.output or POST_REVIEW_DIR / default_name, task_path)
        payload, frame = load_tasks(task_path)
    except (UnsafeOutputError, DatasetIntegrityError) as exc:
        parser.error(str(exc))
    split = args.split or payload.get("split", "custom")
    if args.layer == "operation":
        result = evaluate_operation(payload, frame)
    elif args.parser == "rules":
        from nl_parser import parse_question
        result = evaluate_nl(payload, frame, parse_question, exclude=set())
        result["parser"] = "rules"
    else:
        from llm_parser import FEW_SHOT_IDS, LLMParser
        llm = LLMParser()
        # Few-shot examples come from dev; never score them.
        result = evaluate_nl(payload, frame, llm.parse,
                             exclude=set(FEW_SHOT_IDS) if args.split == "dev" else set())
        result["parser"] = "llm"
        result["model"] = llm.describe()
    result["split"] = split
    result["dataset"] = dict(payload["dataset"], verified_sha256=True)
    result["evidence_label"] = EVIDENCE_LABEL
    write_result(output, result)
    summary = {k: v for k, v in result.items() if k not in {"tasks", "dataset"}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
