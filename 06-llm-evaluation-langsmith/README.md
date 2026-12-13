# 06: LLM Evaluation with LangSmith & Embedding Distance

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview
An evaluation framework for LLM summarization on the CNN/DailyMail news dataset. It has two parts:

- a reproducible offline ROUGE comparison of two T5 checkpoints against a Lead-3 baseline on 500 frozen test articles
- an exploratory LangSmith notebook that traces T5 and OpenAI GPT summaries and scores them by embedding distance

## Key Skills Demonstrated
- LangSmith dataset creation and evaluation pipelines
- Embedding distance as an automated evaluation metric (no human labels needed)
- Tracing and observability for LLM applications
- Paired bootstrap comparison of models on a frozen test sample

## Tech Stack
| Component | Library |
|---|---|
| Evaluation framework | LangSmith |
| LLM orchestration | LangChain |
| Open-source models | T5-base, T5-CNN-DM (Hugging Face) |
| Proprietary model | OpenAI GPT |
| Dataset | CNN/DailyMail 3.0.0 |
| Metrics | ROUGE-1/2/Lsum, cosine embedding distance |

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

## Results

Both T5 checkpoints beat the first three sentences of the article (Lead-3) on
500 frozen CNN/DailyMail test articles. Scores are stemmed ROUGE F1 × 100 with
paired 95% article-bootstrap intervals (1,000 resamples).

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lsum minus Lead-3 (95% CI) |
|---|---|---|---|---|
| Lead-3 | 40.13 | 17.29 | 36.33 | reference |
| T5-base | 41.43 | 19.11 | 38.45 | +2.12 [1.13, 3.13] |
| T5 CNN/DM | 41.39 | 18.77 | 38.40 | +2.07 [1.06, 3.09] |

The difference between the two T5 models is +0.05 ROUGE-Lsum points
[-0.95, 1.06] for T5-base over T5 CNN/DM. No clear difference was detected,
which does not establish that they are equivalent. The checkpoints come from
different pre-training lineages, so their gap does not measure the effect of
fine-tuning. The 512-token input budget truncated 83% of the articles.
CNN/DailyMail exposure during pre-training is possible for T5-base. ROUGE
measures word overlap, not factual accuracy.

The [result record](notes/SUM06_CPU_T5_RESULTS_2026-10-26.md) has the protocol,
provenance and verification steps. The scores are in
[`results/cnndm_test500_cpu_t5_scores_v1.json`](results/cnndm_test500_cpu_t5_scores_v1.json).
To recheck the aggregation and intervals without a model or dataset:

```bash
python scripts/verify_cpu_t5_results.py
```

## Exploratory LangSmith notebook

The notebook runs each model's summaries through a LangSmith `embedding_distance` evaluator and links out to the resulting experiments (`T5-BASE`, `T5-FineTuned`, `OpenAI-GPT4o-mini`) on the LangSmith dashboard rather than printing or saving the distance scores locally, so no numeric embedding-distance values are available in this repository to report here. The evaluation dataset saved in the notebook also has only 3 example articles, too small to treat any ranking as a robust benchmark.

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
establish a reliable model ranking. The held-out model results are the
500-article comparison under [Results](#results).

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
validation split.

**Train/test overlap (2026-10-24, CPU).** `scripts/cnndm_split_overlap.py`
compares normalized fingerprints of all 11,490 test articles with the 287,113
train articles at the same pinned revision (file SHA-256 values in
`results/cnndm_split_overlap_v2.json`): 0 exact article matches, 0 shared ids,
1 test article whose first 60 normalized tokens match a train article, and 6
test highlights identical to a train highlight. Against validation: 0 exact,
0 prefix matches, 8 identical highlights. The 500 articles of the frozen
model-comparison sample have 0 matches in every category (exact article,
first-60-token prefix, id, identical reference summary) against both train and
validation.

**Model provenance.** These checkpoints are not three points on one training
axis, so differences between them should not be read as the effect of a single
change:

| Name | Checkpoint (revision) | What it is | CNN/DM exposure |
|---|---|---|---|
| `t5_base` | `t5-base` (`a9723ea`) | Original T5, released after multi-task pre-training; ships a `summarize: ` prefix | Possible: the T5 paper's multi-task mixture includes CNN/DM, while the model card lists only GLUE/SuperGLUE. Not zero-shot evidence |
| `flan_t5_base` | `google/flan-t5-base` | Instruction-tuned on the FLAN collection; supported by the scripts, not scored here | Likely, through FLAN's summarization tasks; mixture not verified here |
| `t5_cnndm` | `flax-community/t5-base-cnn-dm` (`ca9588f`) | Fine-tuned from `flax-community/t5-base-openwebtext`, not from `t5-base` | Fine-tuned on CNN/DM; the card does not state the split |

The `t5_cnndm` card reports test ROUGE-Lsum 22.6 with a mean generation length
of 19 tokens, which suggests a 20-token generation cap rather than the model's
capacity. Its figures are not comparable to the scores produced here.

**Comparison protocol.** `scripts/generate_summaries.py --ids
results/cnndm_test_sample_seed0_n500.ids.txt` gives every model the same 500
deduplicated test articles, the same `summarize: ` prompt, a 512-token input
budget (the T5 models share one SentencePiece vocabulary, so the budget is
identical in tokens) and the same explicit decoding: 4 beams, length penalty
1.0, at most 128 new tokens, no repeated trigrams, no sampling. Checkpoint
defaults such as T5's `length_penalty=2.0, min_length=30` are not applied.
Each prediction row records the untruncated input length, truncation, output
length, whether the 128-token cap was hit and any error. Failed articles are
scored as empty summaries rather than dropped. Generation checkpoints every
batch per model; `--resume` continues only when the model id, resolved model
commit, decoding settings, prompt template text (by SHA-256), batch size, test
file and frozen ids all match the saved run. Whole-file writes go through a
fsynced temporary file and an atomic rename. A failure before the rename leaves
the previous checkpoint intact; if only the final directory fsync fails, the new
file is already in place but may not survive a system crash. `scripts/score_predictions.py` rejects duplicate ids, checks with
`--ids` that the rows cover the frozen sample exactly, and reports stemmed ROUGE-1/2/Lsum with 95% bootstrap intervals, paired
differences against Lead-3 on the same articles, paired differences between
every pair of models, and the truncation and failure counts. ROUGE-Lsum here
is the `rouge-score` sentence-level variant; it is not the LCS ROUGE-L of
`offline_eval.py`. Reproduce the Lead-3 baseline:

```bash
pip install pandas pyarrow rouge-score==0.1.2
python scripts/cnndm_lead3_baseline.py --test test.parquet --validation validation.parquet \
  --output results/cnndm_lead3_test_v1.json
```

**Notebook fix.** `summarize()` moved the generated ids to the model's device
instead of the tokenized inputs, which fails on a GPU runtime; the inputs are
now moved before `generate`.
