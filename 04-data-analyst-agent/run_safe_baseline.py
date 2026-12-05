"""CLI for the deterministic, CPU-only CSV analysis held-out baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from safe_baseline import evaluate_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.resolve() in {args.csv.resolve(), args.tasks.resolve()}:
        parser.error("Output must not overwrite input CSV or tasks JSON")

    frame = pd.read_csv(args.csv)
    with args.tasks.open("r", encoding="utf-8") as handle:
        tasks = json.load(handle)
    if not isinstance(tasks, list) or not all(isinstance(t, dict) for t in tasks):
        parser.error("Tasks JSON must be a list of objects")
    result = evaluate_tasks(frame, tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"count": result["count"], "accuracy": result["accuracy"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
