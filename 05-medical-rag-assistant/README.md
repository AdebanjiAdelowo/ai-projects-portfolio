# 05: Medical RAG Assistant with LangChain & ChromaDB

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview
A conversational medical assistant that uses Retrieval-Augmented Generation (RAG) to answer clinical questions from a structured medical knowledge base. The system retrieves relevant disease information from ChromaDB and passes it to an LLM, enabling accurate, grounded answers with conversation memory.

## Key Skills Demonstrated
- RAG pipeline: document loading → chunking → embedding → vector store → retrieval
- LangChain agent with custom tools and ReAct reasoning
- ChromaDB for persistent vector storage
- Conversation memory with `ConversationBufferWindowMemory`
- Domain-specific tool routing (medical vs non-medical queries)

## Tech Stack
| Component | Library |
|---|---|
| LLM | OpenAI (via LangChain) |
| Vector store | ChromaDB |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Agent framework | LangChain ReAct |
| Dataset | MedQuad Medical Q&A (Hugging Face) |

## Notebooks
| Notebook | Description |
|---|---|
| [medical_rag_assistant.ipynb](notebooks/medical_rag_assistant.ipynb) | Full RAG pipeline + conversational agent with medical knowledge base |

## Setup
```bash
pip install -r requirements.txt
```

Set your OpenAI API key in a `.env` file:
```
OPENAI_API_KEY=your-key-here
```

## Architecture
```
User Query
    │
    ▼
LangChain ReAct Agent
    │
    ├─ Medical query? ──► ChromaDB retrieval ──► LLM answer
    │
    └─ General query? ──► LLM direct answer
         │
         ▼
  Conversation Memory (context-aware follow-ups)
```

## CPU-only held-out retrieval benchmark

Use the separate BM25 baseline to evaluate document retrieval without running
the medical LLM or downloading model weights:

```bash
cd 05-medical-rag-assistant
python run_retrieval_baseline.py \
  --documents path/to/documents.json \
  --questions path/to/heldout_questions.json \
  --tuning-questions path/to/tuning_questions.json \
  --k 5 --output results/bm25_heldout.json
```

`--tuning-questions` is optional, but recommended to enforce source-disjoint
tuning and held-out question groups. Documents are JSON objects with `id`,
`text`, and `source_id`. Questions have `id`, `question`,
`relevant_ids` (a nonempty list of document IDs), and `source_id`.
Use independently established relevance labels, not labels inferred from BM25
outputs. The script checks that every relevant ID exists in the corpus and
writes Recall@k, nDCG@k, and per-query rankings.

Questions may instead carry graded `relevance` (`{doc_id: grade}`); recall and
MRR then count grades `>= --min-grade` and nDCG uses gain `2**grade - 1`. When
tuning questions include text, exact (normalized) question overlap with the
held-out set is rejected as well as shared `source_id`s. 95% CIs come from a
query bootstrap (`--bootstrap`, default 2000).

## External held-out retrieval result: TREC 2017 LiveQA-Med (measured 2026-10-20, CPU)

`scripts/run_liveqa_eval.py` evaluates BM25 (fixed `k1=1.5, b=0.75`, nothing
tuned) on real consumer health questions from TREC 2017 LiveQA-Med, using the
MedQuAD authors' graded judgments of MedQuAD answers for those questions
(Excellent=3, Incomplete=2, Related=1, Incorrect=0; Excellent and Incomplete
count as correct). The questions come from a different source than MedQuAD's
templated questions (0 exact overlaps for the original questions).

**Data provenance.** [MedQuAD](https://github.com/abachaa/MedQuAD) (commit
`577bd37`) and [LiveQA_MedicalTask_TREC2017](https://github.com/abachaa/LiveQA_MedicalTask_TREC2017)
(commit `725a2d9`), both CC BY 4.0; hashes of the qrels, answer CSV and question
XML are recorded in each results file. The data are not committed. The notebook
itself loads `keivalya/MedQuad-MedicalQnADataset` from Hugging Face, a 16,407-row
re-upload with **no declared license** and no source or document ids, so it
cannot support source-disjoint evaluation; prefer the original repository.

**Integrity issues found and handled.**
- MedQuAD removed the answers of its three MedlinePlus subsets for copyright;
  only answers that were judged for these test questions survive (in the qrels
  CSV). Indexing them would leak the judgments into the corpus, so the *open*
  protocol indexes only the 16,373 answers of the 9 complete subsets, and the
  *pool* protocol re-ranks each question's judged answers instead.
- The qrels' `{source}_{doc}_Sec{n}` ids do not follow the released XML's pair
  order for NHLBI, NIDDK, NIHSeniorHealth and CDC (e.g. `NHLBI_0000051_Sec4` is
  a symptoms answer in the qrels but risk factors in the XML). Judged answers
  are therefore mapped to XML answers by text within the same document:
  362 by id, 81 remapped by text, 3 ambiguous (dropped), 0 collisions.
- 168 (question, answer) pairs are judged twice with different labels. Both the
  lenient (`max`) and strict (`min`) grade are reported.

Results at k=10, mean with 95% query-bootstrap CI
(`results/liveqa_bm25_v1_conflict_{max,min}.json`):

| Protocol | Query text | BM25 index | n (max / min) | nDCG@10, max policy | nDCG@10, min policy | Recall@10, max policy |
|---|---|---|---|---|---|---|
| Open (16,373 answers) | Original consumer question | question + answer | 39 / 34 | 0.259 [0.174, 0.359] | 0.272 [0.178, 0.369] | 0.403 [0.273, 0.543] |
| Open | Original consumer question | answer only | 39 / 34 | 0.225 [0.148, 0.314] | 0.235 [0.150, 0.323] | 0.373 [0.246, 0.504] |
| Open | NLM expert summary | question + answer | 39 / 34 | 0.434 [0.342, 0.537] | 0.439 [0.325, 0.553] | 0.624 [0.496, 0.746] |
| Pool re-ranking | Original consumer question | question + answer | 78 / 73 | 0.544 [0.497, 0.592] | 0.538 [0.487, 0.589] | 0.688 [0.625, 0.751] |
| Pool re-ranking | NLM expert summary | question + answer | 78 / 73 | 0.672 [0.626, 0.717] | 0.657 [0.607, 0.703] | 0.823 [0.768, 0.874] |
| Pool re-ranking | — | fixed random order (reference) | 78 / 73 | 0.414 [0.370, 0.459] | 0.418 [0.371, 0.467] | 0.507 [0.432, 0.582] |

What this supports: lexical retrieval ranks judged-correct MedQuAD answers well
above chance, and rewriting the consumer question into an expert summary helps
substantially, which points at question understanding as the main gap. What it
does not support: anything about the notebook's OpenAI-embedding retriever or
the LLM's answers, which were not run (they need API access); open-retrieval
estimates rest on 34-39 questions and unjudged retrieved answers count as wrong,
so they are incomplete-judgment estimates, not bounds (see "How incomplete judgments affect the
open protocol" below). One NLM summary exactly matches a MedQuAD question.

**Dense and hybrid retrieval (measured 2026-10-20, CPU).** `scripts/dense_liveqa_eval.py`
uses `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, revision `1110a24`, mean pooling,
256-token truncation) on the identical corpus, mapping and qrels, and fuses it with BM25 by
reciprocal rank fusion (k=60). Nothing was tuned on these questions. Differences are paired
over the same questions (95% bootstrap CI); `max` policy, `min` gives the same conclusions
(`results/liveqa_dense_minilm_v1_conflict_{max,min}.json`):

| Protocol, query | Retriever | n | nDCG@10 | Recall@10 | nDCG@10 minus BM25 |
|---|---|---|---|---|---|
| Open, original question | BM25 | 39 | 0.259 [0.174, 0.359] | 0.403 | — |
| Open, original question | Dense (MiniLM) | 39 | 0.387 [0.277, 0.500] | 0.497 | +0.128 [+0.033, +0.230] |
| Open, original question | Hybrid RRF | 39 | 0.453 [0.350, 0.566] | 0.555 | +0.194 [+0.124, +0.274] |
| Open, NLM summary | Hybrid RRF | 39 | 0.638 [0.534, 0.744] | 0.751 | +0.204 [+0.115, +0.297] |
| Pool re-ranking, original question | Dense (MiniLM) | 78 | 0.811 [0.765, 0.852] | 0.850 | +0.267 [+0.207, +0.328] |

So a small general-purpose encoder already beats lexical retrieval on consumer health questions.
The hybrid has the highest mean in the open setting, but its paired gain over dense retrieval alone
is +0.066 [-0.017, +0.154] (max policy), so it is not established over dense on 39 questions; dense
and BM25 are also indistinguishable with the NLM summary query (+0.036 [-0.037, +0.112]). All paired
differences are regenerated from the saved per-query scores by `scripts/paired_differences.py`
(`results/liveqa_paired_differences_v1_conflict_{max,min}.json`). This is still retrieval only; the
notebook's OpenAI `text-embedding-ada-002` retriever and the LLM answers are not evaluated. Corpus
embedding took 141 s on CPU.

**How incomplete judgments affect the open protocol** (`scripts/liveqa_diagnostics.py`,
`results/liveqa_diagnostics_v1_conflict_max.json`). Only 13.6% (BM25), 17.4% (dense) and 20.8%
(hybrid) of the top 10 answers for the original question carry any judgment, and unjudged answers
count as wrong. The open-protocol scores are therefore incomplete-judgment estimates. They are not
lower bounds: if some unjudged answers are in fact relevant, DCG can rise, but the ideal ranking used
for normalization gains those answers too, so nDCG@10 (and Recall@10, whose denominator grows) can
move in either direction. Only MRR@10 and precision cannot fall when unjudged answers turn out
relevant. Scoring only judged answers (condensed nDCG@10: unjudged answers removed before cutting at
10) gives BM25 0.788 [0.702, 0.862], dense 0.847 [0.764, 0.917] and hybrid 0.861 [0.794, 0.918].
This is a sensitivity analysis, not corrected ground truth: it ranks each retriever only among the
answers the original assessors chose to judge, a selected subset that can favour systems resembling the
ones that built the judgment pool. The order of means is the same in both views, but neither view
bounds the true value. Crediting unjudged exact-text duplicates of judged answers changes nDCG@10 by
less than 0.015.
About 42% of the judged-correct answers (question plus answer text) are longer than MiniLM's 256-token window. The NLM summaries
are close paraphrases of MedQuAD's templated questions (13 of 104 with token Jaccard of at least
0.5; the original questions have none), so the summary rows describe an expert-rewritten query.
For the 10 open-protocol questions where the hybrid has no correct answer in the top 10, the gap is usually on the query side:
abbreviations (VDRL for syphilis, DVT), misspellings and vague requests.

**Corpus versions.** Seven CancerGov files share the document id `0000013_2`, so keying answers by
the qrels-style id dropped 34 of the 16,407 open-subset answers (none of them judged). Corpus v2
keeps them; the scripts default to v2 and `--corpus-version v1` reproduces the files above exactly.
With v2, question-and-answer BM25 results are unchanged and answer-only rows move by at most 0.003
(`results/liveqa_bm25_v2_conflict_{max,min}.json`).

**Development experiments (MedQuAD questions only).** `scripts/medquad_dev_eval.py` chooses
retrieval settings without issuing any LiveQA query. Queries are MedQuAD questions; an answer is
relevant when it shares the query's focus and question type; groups with any LiveQA judgment or a
LiveQA test focus are excluded; the rest are split by group into a selection half and a confirmation
half (400 queries each, answer-only index). The separation is by (focus, question type) group, not
by source institution: the same nine NIH sources supply both halves and the LiveQA open corpus, and a
condition can recur under a differently worded focus. nDCG@10 on the confirmation half
(`results/medquad_dev_{select,confirm}_v1.json`):

| Retriever | nDCG@10 | Recall@10 |
|---|---|---|
| BM25 (k1 1.5, b 0.75) | 0.545 [0.512, 0.578] | 0.793 |
| Dense MiniLM, 256-token truncation | 0.655 [0.619, 0.688] | 0.841 |
| Dense MiniLM, max over 256-token passages | 0.658 [0.623, 0.692] | 0.853 |
| Hybrid RRF (k 60) | 0.658 [0.624, 0.692] | 0.862 |
| Hybrid RRF, cross-encoder re-ranking of the top 50 | 0.768 [0.737, 0.798] | 0.885 |

Re-ranking adds +0.110 [+0.083, +0.135] over the hybrid (selection half: +0.124). BM25 parameters
(16 settings, 0.540 to 0.550) and passage splitting gave no gain, so they stay fixed. The re-ranker is
`cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, revision `233902d`, trained on MS MARCO). These
templated questions are easier than consumer questions and the equal-weight hybrid ranks slightly
below dense alone on them, so the development gain is not a LiveQA estimate. The candidates were
chosen after the LiveQA BM25, dense and hybrid results, the judgment-coverage diagnostics and several
failed LiveQA questions had been inspected, and keeping equal-weight fusion was argued partly from the
LiveQA hybrid-versus-dense direction, so a LiveQA run of this configuration would not be a blind
test. The configuration is fixed in `scripts/rerank_liveqa_eval.py` and has not been run on LiveQA.

Reproduce (about 10 s per policy for BM25). `run_liveqa_eval.py` and `dense_liveqa_eval.py`
overwrite whatever `--output` names, so always write to a fresh directory outside `results/` and
compare against the committed files; never point them at `results/`.

```bash
git clone https://github.com/abachaa/MedQuAD ../data/MedQuAD
git -C ../data/MedQuAD checkout 577bd37b96c02d1833b2c9eed2de9f96964e96cb
git clone https://github.com/abachaa/LiveQA_MedicalTask_TREC2017 ../data/LiveQA_MedicalTask_TREC2017
git -C ../data/LiveQA_MedicalTask_TREC2017 checkout 725a2d914e9794afbb897ac2006e3b0c6a7834c4
unzip ../data/MedQuAD/QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip -d ../data/liveqa_qrels
OUT=$(mktemp -d)   # fresh, untracked
uv run --locked python scripts/run_liveqa_eval.py --medquad ../data/MedQuAD \
  --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
  --conflict-policy max --corpus-version v1 --output "$OUT/liveqa_bm25_v1_conflict_max.json"
uv run --locked --group dense python scripts/dense_liveqa_eval.py --medquad ../data/MedQuAD \
  --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
  --conflict-policy max --corpus-version v1 \
  --output "$OUT/liveqa_dense_minilm_v1_conflict_max.json"   # ~3 min on an idle CPU
```

Repeat with `--conflict-policy min` for the strict-label files. Rankings, counts and intervals match
the committed files; floating-point values agree to about 1e-15.

**Limitations:** This measures retrieval only, not answer correctness,
medical safety, clinical validity, or abstention quality. This research
prototype is not a medical device and must not be used for clinical decisions.
