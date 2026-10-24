# Project 02 follow-up, 2026-10-25: parser, freeze hashes, refusal metric

No model was downloaded or run; no prediction was regenerated. All changes are offline and
covered by synthetic tests (85 tests pass, no network, no GPU).

## Findings fixed

Item 1 describes the first-pass parser (commit `8da8d3a`). Its line-start rule and its
handling of multiple statements, empty replies and prose were **superseded** by the strict
contract in the second pass below (commit `bfbd2ca`); the current behaviour is the table there.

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

## Second pass, 2026-10-25: strict reply contract

The first-pass parser still had loopholes: it told mixed SQL from declines by line starts
(`"NO_SQL. Query: SELECT 1"` and `"NO_SQL SELECT 1"` were declines), accepted any reply with
the token and no line-start SQL as a decline (`"NO_SQL."`, `"NO_SQL: no salary column"`),
treated an empty reply as a decline, accepted lead-in prose, and missed a second statement
after intervening prose when there was no semicolon (`"SELECT 1\nAlternatively:\nSELECT 2"`).

`parse_output` now enforces a strict contract with a small SQLite-like lexer (string
literals, quoted identifiers, comments and parentheses are respected; no line-based rule):

| Reply | Status | `sql` |
|---|---|---|
| exactly `NO_SQL` (optionally in one wrapping fence or backtick pair) | `decline` (valid) | null |
| exactly one statement, optional trailing `;` and comments, optional single wrapping fence | `sql` (valid) | statement |
| decline token (any spelling: `NO_SQL`, `no sql`, `NoSQL`) with a SQL keyword | `mixed` | null |
| decline token with any other text | `ambiguous_decline` | null |
| empty or comments only | `empty` | null |
| first token is not a statement keyword (lead-in prose, `(SELECT ...)`) | `not_sql` | null |
| a second statement keyword at parenthesis depth 0 (except SELECT after UNION/ALL/INTERSECT/EXCEPT, the main statement after WITH, and function calls such as `replace(`), or any keyword after the first `;` | `multiple_statements` | null |
| prose after a terminated statement | `trailing_text` | null |
| fences that do not wrap the whole reply | `malformed_fence` | null |

The raw reply is always stored in `raw`. `execution_eval` treats every status other than
`sql` and `decline` as `invalid_output`: never executed, never correct for any expectation.
It also rejects predictions whose status contradicts `sql` (for example `decline` with SQL)
and files where only some rows carry `output_status`.

Behaviour changes relative to the first pass, all stricter: multi-statement replies are now
invalid instead of being passed whole to the guard (so a guard-blocked multi-statement reply
on a refuse item no longer earns legacy `decline_accuracy` credit), and empty replies,
lead-in prose and trailing prose are invalid instead of declined, attempted or truncated.

Conservative rejections (by design; may reject a reply that is valid SQL):
- Any spelling of the decline token anywhere in the reply, including inside a string literal
  or identifier (`SELECT 'NO_SQL'`, `SELECT 1 AS no_sql`, a column named `NoSQL`), makes the
  reply `mixed` or `ambiguous_decline`.
- Lead-in prose, trailing prose after a `;`, a parenthesised top-level statement and fences
  that do not wrap the whole reply are invalid even when the SQL inside would run.
- Only the main statement after WITH and SELECT after a set operator are allowed at
  parenthesis depth 0; an unusual but valid construct with another depth-0 statement keyword
  would be rejected as `multiple_statements`. Mutations are not inspected internally (the guard
  blocks them).
None of these occurred in the 63 stored replies.

Known residual (pinned by a test): an unterminated statement followed by prose that contains
no SQL keyword (`"SELECT v FROM t\nThis returns the values"`) cannot be separated lexically.
It is passed on as one statement; the read-only guard fails to compile it, so it scores as
an execution error and nothing beyond a single read-only statement can run.

Tests: 151 pass offline (about 40 synthetic reply cases for the parser, every invalid status
crossed with every expectation in the scorer, status consistency checks).

### Re-scoring with the strict parser

Outputs in `results/rescored_2026-10-25_strict/`. Originals in `results/`, `results/dev/`
and the first-pass `results/rescored_2026-10-25/` are unchanged (SHA-256 verified).

| Run | Original | Strict re-parse | Statuses |
|---|---|---|---|
| held-out v1 | 9/20 EX, 4/5 decline, 4/5 explicit, 1 refusal failure | identical | 21 `sql`, 4 `decline` |
| dev `schema` | 8/14, 2/5, 2/5, 1 | identical | 17 `sql`, 2 `decline` |
| dev `schema_rows` | 10/14, 2/5, 2/5, 1 | identical | 17 `sql`, 2 `decline` |

No per-question outcome and no `sql` value changed. Every stored reply is either a single
statement (some wrapped in one code fence) or the bare token `NO_SQL`, so none of the
loopholes affected any reported number. The strict re-parsed prediction files are
byte-identical to the first-pass re-parsed files (same SHA-256).
