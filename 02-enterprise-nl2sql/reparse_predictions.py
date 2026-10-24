"""Re-derive "sql" and "output_status" from the stored raw model replies.

No model is called: each prediction's "raw" text is parsed again with
generate_predictions.parse_output. The earlier "sql" is kept as "sql_original"
so the two parses can be compared; the input file is never overwritten.

Example:
  python reparse_predictions.py --input results/heldout_predictions_v1.jsonl \
      --output results/reparsed_v1_1/heldout_predictions_v1.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from generate_predictions import parse_output, sha256_bytes


def reparse(predictions):
    out = []
    for p in predictions:
        if "raw" not in p:
            raise ValueError(f"{p['id']}: no raw reply stored; cannot re-parse")
        sql, status = parse_output(p["raw"])
        out.append({**p, "sql": sql, "output_status": status, "sql_original": p.get("sql")})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the input")
    data = args.input.read_bytes()
    predictions = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    result = reparse(predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in result),
                           encoding="utf-8")
    changed = [p["id"] for p in result if p["sql"] != p["sql_original"]]
    meta = {"input": str(args.input), "input_sha256": sha256_bytes(data),
            "statuses": dict(Counter(p["output_status"] for p in result)),
            "sql_changed_ids": changed}
    args.output.with_suffix(".reparse.json").write_text(json.dumps(meta, indent=2) + "\n",
                                                        encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
