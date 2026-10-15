# 06: LLM Evaluation with LangSmith & Embedding Distance

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview
A systematic evaluation framework comparing LLM summarization quality using LangSmith tracing and embedding-based distance metrics. Benchmarks a base T5 model, a fine-tuned T5 variant, and OpenAI GPT on the CNN/DailyMail news summarization dataset.

## Key Skills Demonstrated
- LangSmith dataset creation and evaluation pipelines
- Embedding distance as an automated evaluation metric (no human labels needed)
- Comparing open-source (Hugging Face) vs proprietary (OpenAI) model quality
- Tracing and observability for LLM applications
- Cost-quality tradeoff analysis across model tiers

## Tech Stack
| Component | Library |
|---|---|
| Evaluation framework | LangSmith |
| LLM orchestration | LangChain |
| Open-source models | T5-base, T5-CNN-DM (Hugging Face) |
| Proprietary model | OpenAI GPT |
| Dataset | CNN/DailyMail 3.0.0 |
| Metric | Cosine embedding distance |

## Notebooks
| Notebook | Description |
|---|---|
| [llm_evaluation_langsmith_updated.ipynb](notebooks/llm_evaluation_langsmith_updated.ipynb) | Full evaluation pipeline: dataset creation → model inference → embedding distance scoring → comparison |

## Setup
```bash
pip install -r requirements.txt
```

Set your API keys in a `.env` file:
```
OPENAI_API_KEY=your-openai-key
LANGCHAIN_API_KEY=your-langsmith-key
HUGGINGFACEHUB_API_TOKEN=your-hf-key
```

## Results Summary

The notebook runs each model's summaries through a LangSmith `embedding_distance` evaluator and links out to the resulting experiments (`T5-BASE`, `T5-FineTuned`, `OpenAI-GPT4o-mini`) on the LangSmith dashboard rather than printing or saving the distance scores locally, so no numeric embedding-distance values are available in this repository to report here. The evaluation dataset saved in the notebook also has only 3 example articles, too small to treat any ranking as a robust benchmark. Not yet measured/available locally: which model achieves the lowest embedding distance.

## Reproducible held-out offline benchmark

Use the dependency-light evaluator to compare frozen model predictions against
a Lead-3 extractive baseline without invoking a model, GPU, or paid API:

```bash
cd 06-llm-evaluation-langsmith
python offline_eval.py --input path/to/heldout_predictions.jsonl \
  --output outputs/heldout_rouge.json
```

Each JSONL record must contain `id`, `article`, `reference`, and an optional
`predictions` object mapping model names to summary strings:

```json
{"id":"article-001","article":"First sentence. Second sentence.","reference":"First sentence.","predictions":{"t5_base":"First sentence."}}
```

Freeze the test split and reference summaries before generating predictions.
Ensure articles in the held-out set do not overlap with training or prompt
selection data. Provide predictions for **every** held-out article for each
evaluated model. The evaluator rejects duplicate IDs and normalized duplicate
articles, and reports per-model ROUGE-1/2/L F1 and per-article metrics.
Scores are lexical-overlap indicators, not a substitute for human assessment
of factuality, faithfulness, or harmful hallucinations.

The existing three-example LangSmith notebook is exploratory and does not
establish a reliable model ranking. No held-out model results are claimed
until a sufficiently sized frozen dataset is actually evaluated.
