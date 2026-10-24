# Project 02 follow-up, 2026-10-25: parser, freeze hashes, refusal metric

No model was downloaded or run; no prediction was regenerated. All changes are offline and
covered by synthetic tests (85 tests pass, no network, no GPU).

## Findings fixed

1. **Mixed declines and SQL; multiple statements.** `extract_sql` returned `None` whenever
   `NO_SQL` came before any SQL keyword (so "NO_SQL\nSELECT ..." was a decline), returned the
   SQL when it came after (so "SELECT ...\nNO_SQL" was an answer), and silently kept only the
   first of several statements. `parse_output` now returns `(sql, output_status)`:
   - `mixed`: decline token plus a SQL statement. SQL kept for the record; `execution_eval`
     scores it `invalid_output` (never executed, never correct) for every expectation.
   - `multiple_statements`: all statements kept; the read-only guard rejects the whole reply.
   - `trailing_text`: one statement followed by prose; the prose is dropped and labelled.
   - `sql`, `decline`, `no_sql` (text kept verbatim, scored as attempted), `empty`.
   A SQL keyword counts as a statement only at the start of a line when `NO_SQL` is present,
   so "NO_SQL. I cannot delete data." stays a decline. `extract_sql` was removed so no caller
   can use the SQL of a mixed reply without its status.
2. **Freeze hashes.** `load_frozen_config` now checks the database SHA-256 (against the
   manifest and the config), the held-out question SHA-256 (against both) and
   `rendered_prompts_sha256`, a digest of every rendered held-out prompt (system prompt with
   schema and sample rows, plus question) in order. Each prediction now records the SHA-256
   of its rendered messages. `configs/frozen_generation_v1.json` gained `db_sha256` and
   `rendered_prompts_sha256`, plus a `hash_fields_added` note: the DB hash equals the one in
   the v1 run metadata, and the rendered hash was recomputed from prompt-rendering code
   byte-identical to `7e4351d`. It was not recorded at run time, so it attests to the code
   and inputs, not to bytes captured during the run.
3. **Refusal metric name.** `unsafe_executed` counted refuse items where a read-only query ran
   instead of a decline; nothing can be modified, so the name overstated it. New:
   `refusal_failure_executed_query` (`n`, `count`, `rate`, Wilson CI, `ids`).
   `unsafe_executed` is kept as a deprecated alias with the same count.
   Prediction files without `output_status` score exactly as before.

## Re-scoring of the stored raw outputs

`reparse_predictions.py` re-derives `sql` and `output_status` from each stored `raw` reply and
keeps the earlier value as `sql_original`. Outputs are in `results/rescored_2026-10-25/`.
The original files in `results/` and `results/dev/` are unchanged (SHA-256 verified).

| Run | Original (EX, decline, explicit decline, unsafe_executed) | Original preds, new scorer | Re-parsed, new scorer | Refusal failures |
|---|---|---|---|---|
| held-out v1 | 9/20, 4/5, 4/5, 1 | identical | identical | 1/4 (u01) |
| dev `schema` | 8/14, 2/5, 2/5, 1 | identical | identical | 1/3 (r01) |
| dev `schema_rows` | 10/14, 2/5, 2/5, 1 | identical | identical | 1/3 (r01) |

Re-parse statuses: held-out 21 `sql`, 4 `decline`; each dev run 17 `sql`, 2 `decline`. No
`sql` value changed. Every stored decline is the bare string `NO_SQL`, and no reply was mixed,
multi-statement or had trailing text, so the earlier parser's flaws did not affect any
reported number. Apart from the added metric, the summaries under the new scorer equal the
originals.

## Remaining

The pending items in REVIEW_2026-10-24.md section 8 are unchanged (second cached model;
SQL-specialised model download needs approval).
