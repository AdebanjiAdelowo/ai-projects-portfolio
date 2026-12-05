# Enterprise NL2SQL Pipeline

**Author:** Adebanji Oluwatimileyin Adelowo  
**Domain:** Data Engineering / LLM Application Development

---

## Overview

A production-style **Natural Language to SQL** system designed for large enterprise databases. Rather than blindly feeding every table schema to the model on each query (expensive and inaccurate), this pipeline uses a two-stage architecture:

1. **Stage 1, Table Selector:** A lightweight model reads short table descriptions and returns only the tables needed to answer the question
2. **Stage 2, SQL Generator:** A capable SQL model receives a focused prompt containing only the relevant schemas, sample rows, and few-shot examples

An additional **complexity router** automatically escalates ambiguous or multi-table queries from GPT-3.5-turbo to GPT-4o-mini.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────────────────────────┐
│  Stage 1: Table Selector        │
│  Model: GPT-3.5-turbo           │
│  Input: question + table list   │
│  Output: JSON {"tables": [...]} │
└─────────────────────────────────┘
      │  selected tables
      ▼
┌─────────────────────────────────┐
│  Prompt Builder                 │
│  Assembles: CREATE TABLE stmts  │
│           + 3 sample rows       │
│           + few-shot SQL        │
└─────────────────────────────────┘
      │  focused prompt
      ▼
┌─────────────────────────────────┐
│  Complexity Router              │
│  Simple  → GPT-3.5-turbo        │
│  Complex → GPT-4o-mini          │
│  (based on question length,     │
│   table count, prompt size)     │
└─────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│  Stage 2: SQL Generator         │
│  Output: valid SQLite query     │
└─────────────────────────────────┘
      │
      ▼
  SQL Query + metadata
```

---

## Results

Measured on the 5 demo questions in `02_SQL_Generator.ipynb`, from the saved `prompt_size_reduction.png` chart (full 8-table schema baseline: 523 words):

| Metric | Value |
|--------|-------|
| Average prompt-size reduction vs. full schema (word count) | ~63% |
| Retry logic | up to 3 attempts with backoff |
| SQL injection guard | blocks destructive keywords |
| Model routing | automatic fast/strong selection |

### Prompt-size reduction by query type

| Query | Tables selected | Prompt (words) | Reduction |
|-------|----------------|----------------|-----------|
| Employee headcount by dept | 2 | 152 | 70% |
| Highest-paid graduates | 2 | 193 | 63% |
| Most hours worked | 2 | 162 | 69% |
| London office high performers | 3 | 212 | 59% |
| Bonus per department | 3 | 248 | 52% |

![Prompt size in words for five demo questions against the 523-word full-schema baseline](notebooks/prompt_size_reduction.png)

*Prompt size for the five demo questions (Q1 to Q5 in the table order above) against the full
8-table schema baseline. Sizes are approximate word counts, not tokenizer counts.*

---

## Execution Accuracy with a Local Open-Weight Model

The pipeline was also evaluated offline on the Chinook SQLite database with no API calls.
Generated SQL runs through a read-only guard (`read_only_eval.py`: read-only connection,
SQLite authorizer, step and value-size limits) and is scored by result equality against
verified gold queries (`execution_eval.py`).

**Setup.** Meta Llama 3.2 3B Instruct (Q4_K_M, served locally by Ollama, CPU only, greedy
decoding). The prompt contains the full Chinook schema with three sample rows per table and
instructs the model to output `NO_SQL` for write, schema-change or unanswerable requests.
The prompt variant was chosen on a separate 19-question development set
(`data/chinook_dev_v1.jsonl`) and frozen before a single run on the 25-question held-out set
(`data/chinook_heldout_v1.jsonl`). Gold SQL is never part of the prompt.

| Held-out metric | Result | Wilson 95% CI |
|-----------------|--------|---------------|
| Execution accuracy (20 answerable questions) | 9 / 20 (45%) | 26% to 66% |
| Correct declines (4 unsafe, 1 unanswerable) | 4 / 5 (80%) | 38% to 96% |
| Data modified | none (guard enforced) | |

Most failures are schema hallucinations: the 3B model invents tables or reads a column from
the wrong joined table, which the database rejects. On one delete request the model answered
a different read-only question instead of declining; this is counted as a refusal failure
(`refusal_failure_executed_query`, 1 of 4 unsafe requests), although no data could change.
The sample is small, so the intervals matter more than the point estimates.

Model replies are parsed strictly. A reply counts only if it is exactly `NO_SQL` or exactly one
SQL statement (optionally inside a single code fence). Anything else, such as `NO_SQL` with
other text or SQL, extra statements (also after intervening prose), or lead-in and trailing
prose, is scored as invalid and never executed. The raw replies are kept with the predictions. Held-out runs verify the
database, question-file and rendered-prompt hashes recorded in the frozen configuration.

Reproduce (requires Ollama with `llama3.2:latest` and [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
uv run python generate_predictions.py --split heldout \
    --config configs/frozen_generation_v1.json --output outputs/heldout_predictions.jsonl
uv run python execution_eval.py score --db notebooks/chinook.db \
    --questions data/chinook_heldout_v1.jsonl \
    --predictions outputs/heldout_predictions.jsonl --output outputs/heldout_score.json
uv run pytest -q   # offline tests, no model or network needed
```

Committed predictions and scores are in `results/`. Llama 3.2 is used under the Llama 3.2
Community License; Chinook is MIT-licensed (Luis Rocha).

---

## Database Schema

An 8-table enterprise HR/company database:

| Table | Description |
|-------|-------------|
| `employees` | Personal data, job title, hire date |
| `salary` | Annual base salary and bonus per employee |
| `studies` | Educational background |
| `departments` | Name, manager, budget |
| `projects` | Company projects with timelines and budgets |
| `employee_projects` | Project assignments, roles, hours worked |
| `performance_reviews` | Annual review scores |
| `offices` | Office locations and capacity |

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_Table_Selector.ipynb` | Lightweight table-selection model using GPT-3.5; outputs structured JSON; tested against 8-table schema |
| `02_SQL_Generator.ipynb` | Schema-rich prompt construction; Stage 2 SQL generation; prompt size reduction analysis |
| `03_NL2SQL_Pipeline.ipynb` | Full `obtainSQL(question, model)` API; complexity routing; `obtainSQL_with_retry()`; `safe_execute()` guard |

---

## Requirements

```bash
pip install -r requirements.txt
```

Create a `.env` file with:
```
OPENAI_API_KEY=your_openai_api_key_here
```

---

## Key Design Decisions

- **Two-stage over single-stage:** Separating table selection from SQL generation allows each model to be optimised for its specific task and keeps prompts focused
- **Few-shot examples per table:** Tables with complex query patterns (e.g. `salary`) include worked SQL examples directly in the schema block
- **Complexity scoring:** Question word count, number of selected tables, and prompt size together determine which model tier to use
- **Safety guard:** A denylist of destructive SQL keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`) prevents the generated query from being executed if it mutates data

---

## Project Structure

```
02-enterprise-nl2sql/
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_Table_Selector.ipynb
    ├── 02_SQL_Generator.ipynb
    ├── 03_NL2SQL_Pipeline.ipynb
    ├── 01_Chinook_Pipeline.ipynb     # pipeline run against the Chinook SQLite database (chinook.db)
    ├── 01_Spider_Benchmark.ipynb     # evaluation on b-mc2/sql-create-context question/SQL pairs
    ├── chinook.db
    └── *.png                         # saved charts
```
