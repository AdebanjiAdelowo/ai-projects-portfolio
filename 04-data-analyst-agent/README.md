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

## Reproducible CPU-only baseline and held-out tasks

The notebook's LangChain pandas agent can execute generated Python. **Do not run
that agent on untrusted data or prompts in a privileged environment.** The
`safe_baseline.py` module provides a separate, deterministic evaluation path
that never evaluates generated code. It is not a security sandbox for the
notebook agent.

Run a small CPU-only baseline without an API key:

```bash
cd 04-data-analyst-agent
python run_safe_baseline.py --csv path/to/data.csv --tasks path/to/heldout_tasks.json --output baseline_results.json
```

The tasks file is a JSON list of frozen, independently checked tasks. Example:

```json
[
  {"id": "count", "operation": "row_count", "expected": 100},
  {"id": "avg", "operation": "mean", "column": "temperature", "expected": 18.5}
]
```

Supported operations are `row_count`, `mean`, `sum`, `min`, `max`,
and `correlation` (requires `other_column`). The output includes
per-task correctness and aggregate accuracy. Freeze the task file **before**
examining test outputs, use a genuinely held-out dataset, and report the
dataset origin and task-generation procedure. No held-out performance is
claimed until a real dataset and frozen tasks have been evaluated.
