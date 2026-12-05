# Frozen evaluation tasks

| File | Split | Dataset | Licence | Tasks |
|---|---|---|---|---|
| `dev_tasks.json` | development | Palmer Penguins, 344 rows (`allisonhorst/palmerpenguins@8957207`) | CC0 1.0 | 43 |
| `heldout_tasks.json` | held-out | UCI Auto MPG, 398 rows (UCI id 9) | CC BY 4.0 | 51 |

The held-out split uses a different dataset with different column names, so a
parser tuned on development questions cannot memorise held-out columns or values.

Categories: `numeric`, `categorical`, `filter` (single equality filter),
`missing`, `invalid` (unknown or non-numeric column), `unsupported` (plots,
forecasts, group-by, comparisons, writes, code or prompt injection, out of
domain) and `malformed_spec` (structured inputs with no question, scored only at
the operation layer).

Protocol:

1. Questions and gold operation specs were written before any parser existed.
   `gold: null` means no faithful operation in the schema answers the question.
2. `expected` was computed by `independent_check.py` (stdlib `csv`, `math` and
   `statistics`; no pandas, no shared code with `safe_baseline.py`). Selected
   values were also checked against awk and against published summary values
   (penguin mean body mass 4201.75 g; Auto MPG mean 23.51 mpg, 6 missing
   horsepower values).
3. The files were committed before parser development. Parsers and few-shot
   prompts are developed on `dev_tasks.json` only; the held-out file is run
   once per parser and results are reported as observed.
4. `python tasks/independent_check.py --verify` recomputes every answer and
   checks the dataset SHA-256 recorded in each file.

Limitation: the same author wrote both splits and the parser, so the held-out
questions are not blind to the author. They are blind to the parser code,
which was written afterwards against development questions only.
