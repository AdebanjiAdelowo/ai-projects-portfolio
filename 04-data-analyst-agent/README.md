# 04: LLM-Powered Data Analyst Agent

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview
An autonomous data analyst agent built with LangChain and OpenAI that can analyze CSV/Excel datasets through natural language. The agent identifies relationships between variables, cleans data, selects appropriate models, and generates visualizations, all from plain English instructions.

## Key Skills Demonstrated
- LangChain agent construction with `create_pandas_dataframe_agent`
- Agentic reasoning: multi-step planning, tool selection, code execution
- Comparing completion vs chat model behavior for agent tasks
- Data analysis and forecasting via LLM-driven Python code generation

## Tech Stack
| Component | Library |
|---|---|
| LLM | OpenAI GPT (via LangChain) |
| Agent framework | LangChain Experimental |
| Data handling | Pandas |
| Dataset | Kaggle Climate Insights |

## Notebooks
| Notebook | Description |
|---|---|
| [data_analyst_agent.ipynb](notebooks/data_analyst_agent.ipynb) | Full agent pipeline: load data → ask questions → generate charts → forecast |

## Setup
```bash
pip install -r requirements.txt
```

Set your OpenAI API key in a `.env` file:
```
OPENAI_API_KEY=your-key-here
```

## What the Agent Can Do
- Describe and summarize a dataset in natural language
- Identify correlations and patterns
- Generate charts (line graphs, bar charts) on demand
- Select and run forecasting models (e.g. ARIMA) for future predictions

## Safe, non-executing evaluation (CPU only)

The notebook's LangChain pandas agent executes generated Python. It is disabled by
default and should only run in a disposable sandbox. The evaluation below never
executes model output: questions are mapped to a closed operation schema, validated,
and run by a fixed pandas executor.

Operations: `row_count`, `missing_count`, `mean`, `median`, `sum`, `min`, `max`,
`std`, `count_distinct`, `most_frequent`, `correlation`, each with an optional
single equality filter. Anything else (plots, forecasts, group-by, comparisons,
editing data, code) is rejected as `unsupported`; unknown or non-numeric columns are
rejected as `invalid_input`.

| Split | Dataset | Licence | Tasks |
|---|---|---|---|
| Development | Palmer Penguins (344 rows) | CC0 1.0 | 43 |
| Held-out | UCI Auto MPG (398 rows, Quinlan 1993) | CC BY 4.0 | 51 |

Expected answers come from an independent standard-library implementation
(`tasks/independent_check.py`). Task files were frozen before the parsers were written.

Held-out results (rule parser, CPU):

| Measure | Result |
|---|---|
| Operation correctness (gold specs) | 40/40 |
| End-to-end accuracy | 44/45 (Wilson 95%: 0.88 to 1.00) |
| Parse accuracy on answerable questions | 28/28 |
| Correct rejection of invalid or unsupported questions | 16/17 |
| Answers given to unanswerable questions | 0/17 |

A later re-run after code review, with stricter refusal of multi-condition and
arithmetic questions, gave 43/45 end to end and 15/17 correct rejections on the same
held-out tasks (post-review, held-out already inspected; `results/post_review/`).

Operation correctness measures the executor alone. Parse accuracy measures how well
questions are mapped to operations. The single error was a group-by question rejected
with the wrong reason. The questions follow a narrow style written by the author, so
these figures do not indicate general language understanding. A schema-restricted
open-weight parser (`llm_parser.py`, TinyLlama-1.1B-Chat) is included; its results are
not reported here.

```bash
cd 04-data-analyst-agent
uv sync --group dev
uv run python fetch_data.py                       # SHA-256 verified, into data/
uv run python tasks/independent_check.py --verify
uv run python evaluate.py --split heldout --layer operation
uv run python evaluate.py --split heldout --layer nl --parser rules
uv run pytest -q tests
```

`run_safe_baseline.py` still accepts the earlier task format (a JSON list of
`{"operation", "column", "expected"}` objects).
