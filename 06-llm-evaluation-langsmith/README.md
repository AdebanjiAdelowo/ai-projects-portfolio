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
establish a reliable model ranking. No held-out *model* results are claimed
until model predictions on a frozen dataset are actually scored.

**ROUGE implementation.** `offline_eval.py` tokenizes on `\w+` without
stemming, and its ROUGE-L is plain LCS over the whole summary, not the
sentence-level `rougeLsum` that CNN/DailyMail papers report. On the full test
split it agrees with Google's `rouge-score` 0.1.2 (`use_stemmer=False`) to a
mean absolute per-article difference of 0.00004 (ROUGE-1/2/L), so it is
correct for what it computes, but its numbers are not comparable to published
results. Use the stemmed `rouge-score` figures below for that.

## Measured baseline: Lead-3 on the CNN/DailyMail test split (2026-10-20, CPU)

`scripts/cnndm_lead3_baseline.py` scores Lead-3 on all 11,490 test articles of
`abisee/cnn_dailymail` 3.0.0 (pinned revision `96df5e6`, parquet SHA-256
recorded in `results/cnndm_lead3_test_v1.json`). No model is run.

| Lead-3, CNN/DM test (n = 11,490) | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---|---|---|---|
| `rouge-score` 0.1.2, stemmed (literature convention) | 39.91 [39.69, 40.12] | 17.38 [17.18, 17.57] | 24.90 [24.71, 25.08] | 36.20 [36.00, 36.40] |
| `rouge-score` 0.1.2, no stemming | 38.50 | 16.90 | 24.32 | 35.11 |
| `offline_eval.py` (no stemming, LCS ROUGE-L) | 38.50 | 16.89 | 24.32 | n/a |

F1 × 100, 95% bootstrap CI over articles (1,000 resamples). The stemmed figures
are within about 0.5 points of the Lead-3 numbers reported by See et al. (2017),
40.34 / 17.70 / 36.57; the gap is consistent with the regex sentence splitter
used here. Any model compared against this baseline has to beat roughly 40/17/36.

**Integrity checks on the test split:** 0 duplicate ids; 2 duplicate articles
and 42 duplicate reference summaries after normalization (kept, so the set
matches the standard 11,490); 0 articles or ids shared with the 13,368-article
validation split. **Train/test overlap is not checked:** the train split is
772 MB, above the approval threshold for downloads. Pending command:

```bash
# needs approval: downloads ~772 MB
for i in 0 1 2; do curl -L -o train-$i.parquet https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/train-0000$i-of-00003.parquet; done
```

**Contamination caveats for the notebook's models.** `flax-community/t5-base-cnn-dm`
is fine-tuned on CNN/DailyMail (per its model card), which is fine if it used
only the train split; its card should be checked for that. The notebook's
"base" model is `google/flan-t5-base`, which is instruction-tuned on more than
1,000 tasks; the FLAN task collection it builds on likely includes CNN/DailyMail
summarization, so it should not be described as an untuned base model on this
benchmark without verifying the mixture. Reproduce:

```bash
pip install pandas pyarrow rouge-score==0.1.2
python scripts/cnndm_lead3_baseline.py --test test.parquet --validation validation.parquet \
  --output results/cnndm_lead3_test_v1.json
```

**Notebook fix.** `summarize()` moved the generated ids to the model's device
instead of the tokenized inputs, which fails on a GPU runtime; the inputs are
now moved before `generate`.
