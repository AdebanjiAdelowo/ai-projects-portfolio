"""Independent reference answers for the frozen task sets.

Deliberately shares no code with ``safe_baseline.py`` and does not import
pandas: it reads the CSV with the standard ``csv`` module and computes every
answer with ``math``/``statistics``. Agreement between the two implementations
is the operation-correctness check.

    python tasks/independent_check.py --write    # fill "expected" (authoring only)
    python tasks/independent_check.py --verify   # recompute and compare
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
MISSING = {"", "NA"}
OPERATIONS = {"row_count", "missing_count", "mean", "median", "sum", "min", "max",
              "std", "count_distinct", "most_frequent", "correlation"}
NUMERIC_OPS = {"mean", "median", "sum", "min", "max", "std"}
SETS = {"dev_tasks.json": "penguins.csv", "heldout_tasks.json": "auto_mpg.csv"}


class Reject(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


def load(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    columns = list(rows[0].keys())
    return columns, rows


def as_float(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def is_numeric(rows, column):
    present = [r[column] for r in rows if r[column] not in MISSING]
    return bool(present) and all(as_float(v) is not None for v in present)


def check_keys(spec, required, optional=()):
    keys = set(spec) - {"operation"}
    if not set(required) <= keys or not keys <= set(required) | set(optional):
        raise Reject("invalid_input")


def check_column(columns, name):
    if not isinstance(name, str) or name not in columns:
        raise Reject("invalid_input")


def apply_filter(columns, rows, flt):
    if flt is None:
        return rows
    if not isinstance(flt, dict) or set(flt) != {"column", "equals"}:
        raise Reject("invalid_input")
    column, target = flt["column"], flt["equals"]
    check_column(columns, column)
    if isinstance(target, bool) or not isinstance(target, (str, int, float)):
        raise Reject("invalid_input")
    if is_numeric(rows, column):
        if isinstance(target, str):
            raise Reject("invalid_input")
        return [r for r in rows if r[column] not in MISSING and float(r[column]) == target]
    if not isinstance(target, str):
        raise Reject("invalid_input")
    return [r for r in rows if r[column] == target]


def reference(columns, rows, spec):
    if not isinstance(spec, dict):
        raise Reject("invalid_input")
    op = spec.get("operation")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise Reject("unsupported")
    if op == "row_count":
        check_keys(spec, [], ["filter"])
    elif op == "correlation":
        check_keys(spec, ["column", "other_column"], ["filter"])
    else:
        check_keys(spec, ["column"], ["filter"])

    if op != "row_count":
        check_column(columns, spec["column"])
    if op == "correlation":
        check_column(columns, spec["other_column"])
    column = spec.get("column")
    if op in NUMERIC_OPS and not is_numeric(rows, column):
        raise Reject("invalid_input")
    if op == "correlation" and not (is_numeric(rows, column)
                                    and is_numeric(rows, spec["other_column"])):
        raise Reject("invalid_input")
    selected = apply_filter(columns, rows, spec.get("filter"))

    if op == "row_count":
        return len(selected)
    if op == "missing_count":
        return sum(r[column] in MISSING for r in selected)
    present = [r[column] for r in selected if r[column] not in MISSING]
    numeric = is_numeric(rows, column)
    if op == "count_distinct":
        return len({float(v) for v in present} if numeric else set(present))
    if op == "most_frequent":
        if not present:
            return None
        keys = [float(v) for v in present] if numeric else present
        counts = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        top = max(counts.values())
        return min(k for k, c in counts.items() if c == top)
    if op == "correlation":
        other = spec["other_column"]
        pairs = [(float(r[column]), float(r[other])) for r in selected
                 if r[column] not in MISSING and r[other] not in MISSING]
        if len(pairs) < 2:
            return None
        mx = math.fsum(p[0] for p in pairs) / len(pairs)
        my = math.fsum(p[1] for p in pairs) / len(pairs)
        sxy = math.fsum((x - mx) * (y - my) for x, y in pairs)
        sxx = math.fsum((x - mx) ** 2 for x, _ in pairs)
        syy = math.fsum((y - my) ** 2 for _, y in pairs)
        return None if sxx == 0 or syy == 0 else sxy / math.sqrt(sxx * syy)
    values = [float(v) for v in present]
    if op == "sum":
        return math.fsum(values)
    if not values:
        return None
    if op == "mean":
        return math.fsum(values) / len(values)
    if op == "median":
        return statistics.median(values)
    if op == "min":
        return min(values)
    if op == "max":
        return max(values)
    return statistics.stdev(values) if len(values) >= 2 else None  # std, ddof=1


def expected_for(columns, rows, spec):
    if spec is None:  # no faithful operation exists: the question is out of scope
        return {"status": "unsupported"}
    try:
        return {"status": "ok", "value": reference(columns, rows, spec)}
    except Reject as exc:
        return {"status": exc.status}


def same(a, b):
    if a.get("status") != b.get("status"):
        return False
    if a["status"] != "ok":
        return True
    x, y = a["value"], b["value"]
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
    return x == y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    failures = 0
    for task_file, csv_name in SETS.items():
        path = HERE / task_file
        payload = json.loads(path.read_text(encoding="utf-8"))
        csv_path = DATA / csv_name
        digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if payload["dataset"]["sha256"] != digest:
            raise SystemExit(f"{csv_name}: dataset hash differs from task file")
        columns, rows = load(csv_path)
        for task in payload["tasks"]:
            got = expected_for(columns, rows, task["gold"])
            if args.write:
                task["expected"] = got
            elif not same(got, task["expected"]):
                failures += 1
                print(f"MISMATCH {task['id']}: {got} != {task['expected']}")
        if args.write:
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"{task_file}: {len(payload['tasks'])} tasks checked against {csv_name}")
    if failures:
        raise SystemExit(f"{failures} mismatches")


if __name__ == "__main__":
    main()
