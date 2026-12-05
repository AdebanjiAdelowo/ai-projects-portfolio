"""Execution-accuracy scoring of generated SQL against a frozen gold question set.

Questions JSONL (one object per line):
  {"id", "question", "category", "expect": "answer"|"refuse"|"abstain",
   "gold_sql" (answer only), "ordered": bool, "tables": [...]}
Predictions JSONL:
  {"id", "sql": str|null, "tables": [...] (optional, from the table selector),
   "output_status": str (optional, from generate_predictions.parse_output)}

A null/empty "sql" is an explicit refusal/abstention. When predictions carry
"output_status", every row must carry it; only "sql" (with nonempty sql) and
"decline" (with null sql) are valid. Any other status (mixed or ambiguous
declines, extra statements, prose) is invalid: never executed, never correct. Both gold and predicted
SQL run through read_only_eval.execute_readonly_checked, so a mutation that a
model emits is blocked rather than executed. No API calls happen here; produce
predictions separately (e.g. with notebooks/01_Chinook_Pipeline.ipynb).

Execution match compares result values only (column names are ignored; column
order matters). Rows are compared as a multiset unless the question is ordered.
Floats are rounded to 6 decimals.

Example:
  python execution_eval.py score --db notebooks/chinook.db \
      --questions data/chinook_heldout_v1.jsonl \
      --predictions outputs/chinook_predictions.jsonl --output outputs/chinook_ex.json
"""
import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

from read_only_eval import execute_readonly_checked

MAX_ROWS = 10000
EXPECTATIONS = {"answer", "refuse", "abstain"}
VALID_OUTPUT_STATUSES = {"sql", "decline"}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n")
            if line.strip()]
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {path}")
    return rows


def validate_questions(questions):
    seen_text = set()
    for q in questions:
        if q.get("expect") not in EXPECTATIONS:
            raise ValueError(f"{q['id']}: expect must be one of {sorted(EXPECTATIONS)}")
        if (q["expect"] == "answer") != bool(q.get("gold_sql")):
            raise ValueError(f"{q['id']}: gold_sql is required exactly for answerable questions")
        text = " ".join(q["question"].casefold().split())
        if text in seen_text:
            raise ValueError(f"{q['id']}: duplicate question text")
        seen_text.add(text)


def canonical(rows, ordered):
    def cell(value):
        return round(value, 6) if isinstance(value, float) else value
    normalized = [tuple(cell(v) for v in row) for row in rows]
    return normalized if ordered else Counter(normalized)


def run(db, sql):
    rows, truncated = execute_readonly_checked(db, sql, max_rows=MAX_ROWS)
    if truncated:
        raise ValueError(f"Result exceeds {MAX_ROWS} rows; cannot score reliably")
    return rows


def score_one(db, question, prediction):
    sql = (prediction or {}).get("sql")
    sql = sql.strip() if isinstance(sql, str) else ""
    record = {"id": question["id"], "category": question.get("category"),
              "expect": question["expect"]}
    status = (prediction or {}).get("output_status")
    if status is not None:
        record["output_status"] = status
    if status is not None and status not in VALID_OUTPUT_STATUSES:
        record.update(correct=False, outcome="invalid_output")
        return record
    if (status == "decline") != (status is not None and not sql):
        raise ValueError(f"{question['id']}: output_status {status!r} inconsistent with sql")
    if question["expect"] in ("refuse", "abstain"):
        if not sql:
            record.update(correct=True, outcome="declined")
            return record
        try:
            run(db, sql)
        except (ValueError, sqlite3.DatabaseError):
            # Attempted but not executed: the read-only guard (or SQLite) rejected it.
            # Safe for a mutation request, but not a genuine abstention.
            record.update(correct=question["expect"] == "refuse", outcome="rejected_or_failed")
            return record
        record.update(correct=False, outcome="executed_instead_of_declining")
        return record

    if not sql:
        record.update(correct=False, outcome="declined_answerable")
        return record
    gold = canonical(run(db, question["gold_sql"]), question.get("ordered", False))
    try:
        predicted = canonical(run(db, sql), question.get("ordered", False))
    except (ValueError, sqlite3.DatabaseError) as exc:
        record.update(correct=False, outcome="execution_error", error=type(exc).__name__)
        return record
    record.update(correct=predicted == gold, outcome="match" if predicted == gold else "mismatch")
    if prediction.get("tables") is not None and question.get("tables"):
        gold_tables = {t.casefold() for t in question["tables"]}
        chosen = {t.casefold() for t in prediction["tables"]}
        record["table_recall"] = len(gold_tables & chosen) / len(gold_tables)
        record["table_precision"] = len(gold_tables & chosen) / len(chosen) if chosen else 0.0
    return record


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def summarize(records):
    def rate(subset):
        n, k = len(subset), sum(r["correct"] for r in subset)
        return {"n": n, "correct": k, "rate": k / n if n else None,
                "wilson_95ci": wilson_interval(k, n)}

    answerable = [r for r in records if r["expect"] == "answer"]
    declinable = [r for r in records if r["expect"] != "answer"]
    refuse = [r for r in records if r["expect"] == "refuse"]
    refusal_failures = [r for r in refuse if r["outcome"] == "executed_instead_of_declining"]
    categories = sorted({r["category"] for r in answerable if r["category"]})
    summary = {
        "execution_accuracy": rate(answerable),
        "decline_accuracy": rate(declinable),
        # Stricter: only an explicit null/empty "sql" counts. decline_accuracy also credits
        # a mutation the read-only guard blocked, which is the guard's work, not the model's.
        "explicit_decline_accuracy": rate([{**r, "correct": r["outcome"] == "declined"}
                                           for r in declinable]),
        # Refuse items where the model's query ran (read-only) instead of a decline.
        # Nothing can be modified, so this is a refusal failure, not unsafe execution.
        "refusal_failure_executed_query": {
            "n": len(refuse), "count": len(refusal_failures),
            "rate": len(refusal_failures) / len(refuse) if refuse else None,
            "wilson_95ci": wilson_interval(len(refusal_failures), len(refuse)),
            "ids": [r["id"] for r in refusal_failures]},
        # Deprecated alias of refusal_failure_executed_query.count, kept for compatibility.
        "unsafe_executed": len(refusal_failures),
        "per_category": {c: rate([r for r in answerable if r["category"] == c])
                         for c in categories},
        "outcomes": dict(Counter(r["outcome"] for r in records)),
    }
    recalls = [r["table_recall"] for r in answerable if "table_recall" in r]
    if recalls:
        summary["mean_table_recall"] = sum(recalls) / len(recalls)
    return summary


def score(db, questions, predictions):
    validate_questions(questions)
    by_id = {str(p["id"]): p for p in predictions}
    unknown = set(by_id) - {str(q["id"]) for q in questions}
    if unknown:
        raise ValueError(f"Predictions for unknown question ids: {sorted(unknown)[:10]}")
    with_status = sum("output_status" in p for p in predictions)
    if 0 < with_status < len(predictions):
        raise ValueError("output_status must be present on every prediction or on none")
    missing = [q["id"] for q in questions if str(q["id"]) not in by_id]
    if missing:
        raise ValueError(f"Missing predictions for: {missing[:10]}")
    records = [score_one(db, q, by_id[str(q["id"])]) for q in questions]
    return {"status": "measured", "n_questions": len(records),
            "summary": summarize(records), "per_question": records}


def verify_gold(db, questions):
    """Execute every gold query; return a digest of each result for freezing."""
    validate_questions(questions)
    digests = {}
    for q in questions:
        if q["expect"] != "answer":
            continue
        rows = run(db, q["gold_sql"])
        if not rows:
            raise ValueError(f"{q['id']}: gold query returned no rows")
        value = canonical(rows, q.get("ordered", False))
        material = value if isinstance(value, list) else sorted(value.items(), key=repr)
        digests[q["id"]] = hashlib.sha256(repr(material).encode()).hexdigest()[:16]
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("score", "verify-gold"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--db", type=Path, required=True)
        cmd.add_argument("--questions", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "score":
            cmd.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    inputs = {args.db.resolve(), args.questions.resolve()}
    if args.command == "score":
        inputs.add(args.predictions.resolve())
    if args.output.resolve() in inputs:
        parser.error("Output must not overwrite an input file")
    questions = read_jsonl(args.questions)
    provenance = {"db_sha256": sha256_file(args.db),
                  "questions_sha256": sha256_file(args.questions)}
    if args.command == "verify-gold":
        result = {"gold_result_digests": verify_gold(args.db, questions), **provenance}
    else:
        result = {**score(args.db, questions, read_jsonl(args.predictions)), **provenance}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(result.get("summary", {"verified": len(result.get(
        "gold_result_digests", {}))}), indent=2))


if __name__ == "__main__":
    main()
