# LLM Portfolio Projects

**Author:** Adebanji Oluwatimileyin Adelowo  
**GitHub:** [AdebanjiAdelowo](https://github.com/AdebanjiAdelowo)  
**Email:** adelowooluwatimileyin@gmail.com

---

A collection of end-to-end projects spanning large language models, computer vision, and generative AI: model optimization, NL2SQL pipelines, embedding-based systems, LangChain agents, RAG, evaluation frameworks, parameter-efficient fine-tuning, diffusion model adaptation, and image segmentation.


## Portfolio overview

This repository collects nine smaller projects across language models, generative AI and computer vision. They were built to explore different parts of the modern AI workflow, from model compression and natural-language-to-SQL systems to retrieval, fine-tuning, diffusion models and image segmentation.

The projects do not all have the same level of experimental evidence, so this repository should be read as a collection rather than as one unified benchmark. Each folder contains some measured results, but in several of them the measurements cover only part of the system.

For that reason, each project's result should stand on its own evidence. In particular, the absolute FinBERT accuracy has likely training-data overlap, the NL2SQL accuracy rests on 25 held-out questions and one local model, and the depth of held-out evaluation varies between projects. The technical sections below keep those results with their qualifications.

## Evidence at a glance

| | |
|---|---|
| **Scope** | Nine LLM, generative AI and computer vision projects |
| **Evidence** | Evaluation depth differs by project, from held-out comparisons of trained models to baselines that cover one component |
| **Important qualifications** | FinBERT absolute accuracy is optimistic because of likely training overlap; NL2SQL accuracy comes from 25 held-out questions with one local model, not the OpenAI pipeline; risk-engine labels are synthetic, and raw-field baselines outperform its embedding models; the LangChain data agent, the medical assistant's answers and BiRefNet segmentation accuracy are not evaluated |
| **How to read this repo** | Treat each numbered folder as a separate project; a result or validation claim does not transfer across the collection |

## Projects

| # | Project | Domain | Key Techniques |
|---|---------|--------|----------------|
| 01 | [Financial Sentiment Distillation](#01-financial-sentiment-distillation) | FinTech / NLP | Pruning, Knowledge Distillation |
| 02 | [Enterprise NL2SQL Pipeline](#02-enterprise-nl2sql-pipeline) | Data Engineering | Multi-stage LLM routing, Prompt Engineering |
| 03 | [Bank Customer Risk Engine](#03-bank-customer-risk-engine) | FinTech / ML | Embeddings, XGBoost, Classification, Multi-output Regression |
| 04 | [LLM-Powered Data Analyst Agent](#04-llm-powered-data-analyst-agent) | Analytics | LangChain Agents, Pandas DataFrame Agent |
| 05 | [Medical RAG Assistant](#05-medical-rag-assistant) | Healthcare / NLP | RAG, ChromaDB, Conversational Memory |
| 06 | [LLM Evaluation with LangSmith](#06-llm-evaluation-with-langsmith) | MLOps / Evaluation | ROUGE, Bootstrap Intervals, LangSmith Tracing |
| 07 | [LoRA & QLoRA Fine-Tuning](#07-lora--qlora-fine-tuning) | Model Training | PEFT, LoRA, 4-bit Quantization |
| 08 | [Diffusion LoRA on Product Images](#08-diffusion-lora-fine-tuning-on-product-images) | Generative AI / CV | SDXL LoRA, DreamBooth, BLIP-2 Captioning |
| 09 | [Product Image Segmentation Pipeline](#09-product-image-segmentation-and-matting-pipeline) | Computer Vision | BiRefNet, GrabCut, FastAPI, Segmentation Benchmarking |

---

## 01 Financial Sentiment Distillation

**Folder:** `01-financial-sentiment-distillation/`

A full model compression pipeline applied to FinBERT, a BERT-based financial sentiment classifier. Starting from the 110M-parameter baseline, the model is first pruned using Taylor-gradient importance scoring, then retrained with knowledge distillation, which recovers the accuracy lost during pruning.

**Pipeline:**
```
FinBERT (baseline) → Attention Head Pruning → Layer Dropping → Knowledge Distillation → Distilled Student
```

**Results:**

| Model | Accuracy | F1 | Params (M) | Size (MB) |
|-------|----------|----|-----------|-----------|
| Baseline FinBERT | 97.57% | 0.9761 | 109.48M | 417.67 MB |
| After Layer Dropping | 61.81% | 0.4804 | 88.22M | 336.55 MB |
| Distilled Student | **96.91%** | **0.9691** | 88.22M | 336.55 MB |

Measured on a 453-sentence split of the Financial PhraseBank. The baseline (`ProsusAI/finbert`) was fine-tuned on that dataset, so most test sentences were probably seen in training: the absolute accuracies are optimistic, and the result is the relative effect of layer dropping and distillation.

A separate three-epoch run also scored 2,388 finance tweets from outside that dataset:

| External tweets | Accuracy (95% interval) | Macro-F1 (95% interval) |
|---|---:|---:|
| FinBERT teacher | 0.725 (0.707 to 0.743) | 0.668 (0.646 to 0.689) |
| Distilled student | 0.730 (0.712 to 0.748) | 0.662 (0.640 to 0.684) |

The student is 19.4% smaller and 1.46 times faster at batch size 32 on a T4, and its external scores are not distinguishable from the teacher's. Across three matched seeds, distillation showed no advantage over ordinary fine-tuning of the pruned model (external macro-F1 0.6595 against 0.6626). See the [project README](01-financial-sentiment-distillation/README.md).

**Tech stack:** PyTorch, HuggingFace Transformers, financial_phrasebank dataset, scikit-learn

---

## 02 Enterprise NL2SQL Pipeline

**Folder:** `02-enterprise-nl2sql/`

A two-stage LLM pipeline that translates natural language business questions into SQL queries against an 8-table enterprise HR/company database. A lightweight model first identifies which tables are needed; a stronger model then generates accurate SQL from a focused prompt.

**Architecture:**
```
User Question → [Stage 1: Table Selector (GPT-3.5)] → Selected Tables
             → [Stage 2: SQL Generator (GPT-3.5 / GPT-4o-mini)] → SQL Query
```

**Results:** approximately 63% average prompt-size reduction in words (measured across 5 demo queries) by selecting only relevant tables, plus automatic model routing between the two stages.

SQL correctness was measured separately on the Chinook database, using a local Llama 3.2 3B model with the full schema in the prompt:

| Held-out metric | Result | 95% Wilson interval |
|---|---:|---:|
| Execution accuracy, answerable questions | 9 / 20 (45%) | 26% to 66% |
| Correct declines, unsafe or unanswerable requests | 4 / 5 (80%) | 38% to 96% |

Most failures were invented tables or misplaced columns. A read-only guard prevented any data change. The two-stage OpenAI pipeline was not part of this accuracy test. See the [project README](02-enterprise-nl2sql/README.md).

**Tech stack:** OpenAI API, Ollama, SQLite, pandas, matplotlib

---

## 03 Bank Customer Risk Engine

**Folder:** `03-bank-customer-risk-engine/`

An embedding-based risk assessment and product recommendation prototype for retail banking, built on 500 synthetic customers. Customer profiles and transactions are encoded into dense vectors, then used to train classifiers (XGBoost, logistic regression) for loan approval and a multi-output regression model for approval probability, default probability and adjusted interest rate. The approval labels are a simple rule applied to the same numeric fields, so the scores say nothing about real credit risk.

**Results:** customer-grouped 5-fold cross-validation, repeated over 10 fold assignments.

| Model | Balanced accuracy | ROC-AUC |
|---|---:|---:|
| Embeddings + logistic regression | 0.736 | 0.813 |
| Embeddings + XGBoost | 0.637 | 0.770 |
| Raw fields + logistic regression | 0.846 | 0.942 |
| Raw fields + histogram gradient boosting | **0.981** | **0.996** |

Models trained on the raw fields score well above the embedding models. Encoding the fields as text loses much of the information the labelling rule depends on. The [project README](03-bank-customer-risk-engine/README.md) has the full protocol and separate baselines on two public credit-default datasets.

**Tech stack:** sentence-transformers, UMAP, XGBoost, scikit-learn

---

## 04 LLM-Powered Data Analyst Agent

**Folder:** `04-data-analyst-agent/`

A data analyst agent built with LangChain and OpenAI that answers plain English requests about a dataset, including correlations, charts and forecasts. The agent runs generated Python, so it is disabled by default and belongs in a disposable sandbox. A separate rule-based baseline maps questions to a fixed set of operations and never executes generated code.

**Results:** the rule-based baseline was tested on frozen held-out tasks for the UCI Auto MPG dataset.

| Held-out measure | Result |
|---|---:|
| Operation correctness | 40 / 40 |
| End-to-end accuracy | 44 / 45 |
| Answers given to unanswerable questions | 0 / 17 |

A later run with stricter refusal rules scored 43 / 45 on the same tasks, which had already been inspected. The questions are templated and few, so the scores do not indicate general language understanding. The LangChain agent itself has not been evaluated. See the [project README](04-data-analyst-agent/README.md).

**Key techniques:** LangChain `create_pandas_dataframe_agent`, agentic reasoning, multi-step tool use, completion vs. chat model comparison.

**Tech stack:** LangChain, LangChain Experimental, OpenAI, Pandas

---

## 05 Medical RAG Assistant

**Folder:** `05-medical-rag-assistant/`

A conversational medical assistant using Retrieval-Augmented Generation (RAG). Embeds a medical Q&A knowledge base into ChromaDB and routes queries through a LangChain ReAct agent, and keeps conversation memory for follow-up questions.

**Architecture:**
```
User Query → ReAct Agent → ChromaDB retrieval (medical) OR direct LLM (general) → Answer
```

**Results:** retrieval was measured on 39 consumer health questions from TREC 2017 LiveQA-Med against 16,373 MedQuAD answers.

| Retriever | nDCG@10 | 95% interval |
|---|---:|---:|
| BM25 | 0.259 | 0.174 to 0.359 |
| Dense (MiniLM) | 0.387 | 0.277 to 0.500 |
| Hybrid (BM25 + dense) | **0.453** | 0.350 to 0.566 |

Both dense and hybrid retrieval beat BM25 on nDCG@10 in paired comparisons. The hybrid's gain over dense retrieval alone is not established on this sample. Answers without a relevance judgment count as wrong, so these are estimates from incomplete judgments. The assistant's OpenAI embeddings, generated answers and clinical safety were not evaluated. This is a research prototype, not a medical device. See the [project README](05-medical-rag-assistant/README.md).

**Tech stack:** LangChain, ChromaDB, OpenAI Embeddings, sentence-transformers, MedQuAD dataset

---

## 06 LLM Evaluation with LangSmith

**Folder:** `06-llm-evaluation-langsmith/`

An evaluation framework for LLM summarization on the CNN/DailyMail dataset. It combines an exploratory LangSmith notebook, which traces T5 and OpenAI GPT summaries and scores them by embedding distance, with a reproducible offline ROUGE comparison.

**Results:** two T5 checkpoints were compared with the first three sentences of each article (Lead-3) on 500 frozen test articles, using identical decoding.

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Lsum gain over Lead-3 (95% interval) |
|---|---:|---:|---:|---:|
| Lead-3 | 40.13 | 17.29 | 36.33 | n/a |
| T5-base | 41.43 | 19.11 | 38.45 | +2.12 (1.13 to 3.13) |
| T5 fine-tuned on CNN/DailyMail | 41.39 | 18.77 | 38.40 | +2.07 (1.06 to 3.09) |

Both models beat Lead-3, and no clear difference between them was detected. They come from different pre-training lineages, so their gap does not measure the effect of fine-tuning. ROUGE measures word overlap, not factual accuracy. The LangSmith notebook covers three articles and saves no numeric scores, so it supports no ranking. See the [result record](06-llm-evaluation-langsmith/notes/SUM06_CPU_T5_RESULTS_2026-10-26.md).

**Tech stack:** LangSmith, LangChain, Hugging Face (T5), OpenAI, CNN/DailyMail dataset

---

## 07 LoRA & QLoRA Fine-Tuning

**Folder:** `07-lora-qlora-finetuning/`

A matched comparison of LoRA and QLoRA on the same Llama 3.2 1B Instruct checkpoint. Both methods train 11.27M adapter parameters, about 0.9% of the model, with identical data, schedule and seed on one Tesla T4.

**Key concepts:**
- **LoRA:** injects trainable low-rank matrices alongside frozen weights (`W' = W + α·AB`)
- **QLoRA:** 4-bit NF4 quantization combined with LoRA, which reduces the memory needed for the frozen weights

**Results:**

| Test partition, 651 held-out prompts | Mean token NLL | Perplexity | Peak training VRAM |
|---|---:|---:|---:|
| Frozen base | 3.261 | 26.06 | n/a |
| LoRA | **2.437** | **11.44** | 11.27 GB |
| QLoRA | 2.471 | 11.84 | **4.92 GB** |

These are the 600-step runs, with the checkpoint selected on validation loss at step 250. QLoRA scores 0.033 nats per token worse than LoRA (95% bootstrap interval 0.030 to 0.036) and uses less than half the training memory. Each configuration was trained with one seed. The metric measures fit to prompt text, not instruction following or response quality. The [project README](07-lora-qlora-finetuning/README.md) reports the 300-step runs, training cost and full protocol.

**Tech stack:** PyTorch, PEFT, bitsandbytes, Transformers, Accelerate, Llama 3.2

---

## 08 Diffusion LoRA Fine-Tuning on Product Images

**Folder:** `08-diffusion-lora-product-images/`

A pipeline for domain adaptation of a Stable Diffusion model (SDXL 1.0) on eyewear product photography using LoRA: only low-rank adapter weights are trained on top of the frozen base model, sized to run in a few hours on a free-tier T4 GPU.

**Pipeline:**
```
Raw Images → Curation (filter / resize / dedup) → BLIP-2 Auto-Caption (+ trigger word)
           → LoRA Training on SDXL U-Net cross-attention → Adapter Checkpoint
           → Inference Comparison Grid · CLIP-score evaluation
```

**Key techniques:**
- LoRA adapter injection into U-Net cross-attention layers (`q`, `k`, `v`, `out`)
- Automated dataset captioning with `Salesforce/blip2-opt-2.7b` plus a structured trigger-word prefix (`sks eyewear`)
- DreamBooth-style training with `diffusers`, `peft`, and `accelerate`
- Before/after qualitative grids and CLIP-score quantitative evaluation
- ComfyUI workflow export for reproducible inference

**Results:** a 120-step pilot personalized SDXL to one pair of pink sunglasses, using four training photographs and one withheld photograph. It took 433.9 seconds on one Tesla T4, including setup and paired inference, and training peaked at 7.99 GB of VRAM. Across six matched pairs, mean CLIP text-image cosine was 0.285 for base SDXL and 0.351 for the adapter. Visual review found only partial identity retention, and several outputs formed catalog collages or changed the frame material and shape. One product and one withheld photograph do not support conclusions about other designs. See the [project README](08-diffusion-lora-product-images/README.md).

**Tech stack:** diffusers, PEFT, accelerate, BLIP-2, SDXL, open_clip, Weights & Biases, ComfyUI

---

## 09 Product Image Segmentation and Matting Pipeline

**Folder:** `09-product-image-segmentation/`

A pipeline for background removal on e-commerce product images. BiRefNet runs behind a common `BaseSegmentationModel` interface and a FastAPI service. The U²-Net and MODNet wrappers are interface stubs without inference code. An evaluation script reports IoU, Dice, MAD and boundary F1.

**Architecture:**
```
Image → [Model: BiRefNet]
      → Raw Mask → Optional CRF/GuidedFilter Refinement
      → RGBA Composite + Alpha mask
      → FastAPI endpoint (/segment, /health)
```

**Models:**

| Model | Architecture | Inference |
|-------|-------------|---------|
| BiRefNet | Swin-B transformer, bilateral reference | implemented, weights from Hugging Face (`zhengpeng7/BiRefNet`) |
| U²-Net | Nested U-Net with RSU blocks | interface stub |
| MODNet | Lightweight matting with semantic/detail/fusion branches | interface stub |

**Results:** non-learned baselines on 120 product masks from Finegrain Product Masks Lite. Each method receives the target's bounding box plus a 5% margin.

| Method | IoU | 95% interval |
|---|---:|---:|
| Whole box as foreground | 0.478 | 0.449 to 0.509 |
| Centre rectangle | 0.547 | 0.519 to 0.574 |
| GrabCut | **0.784** | 0.744 to 0.823 |

These scores are the reference a learned model has to beat. BiRefNet has not been scored on this set. See the [project README](09-product-image-segmentation/README.md).

**Key techniques:**
- Unified `predict(image) → float32 mask` interface for segmentation models
- Resize-with-padding and undo-padding to preserve original aspect ratio
- Optional post-processing refinement (CRF / guided filter) via `--refine` flag
- `SegmentationPipeline` with load-once / call-many lifecycle for efficient batch inference
- FastAPI with module-level model cache (no reload per request)
- Quantitative evaluation script: IoU, Dice, MAD, Boundary F1, throughput (ms/img)

**Tech stack:** PyTorch, HuggingFace Transformers, FastAPI, OpenCV, scikit-image, BiRefNet

---

## Getting Started

### Prerequisites
- Python 3.10+
- GPU recommended (Google Colab T4/L4 works for all projects)

### Installation
```bash
git clone https://github.com/AdebanjiAdelowo/ai-projects-portfolio.git
cd ai-projects-portfolio

# Install dependencies for a specific project
pip install -r 04-data-analyst-agent/requirements.txt
```

### Environment Variables
Create a `.env` file in each project folder as needed:
```
OPENAI_API_KEY=your_openai_key
LANGCHAIN_API_KEY=your_langsmith_key
HUGGINGFACEHUB_API_TOKEN=your_hf_token
```

---

## Techniques Covered

- **Agents & RAG:** LangChain agents, ChromaDB vector stores, ReAct reasoning, tool routing
- **LLM Evaluation:** LangSmith tracing, embedding distance metrics, model benchmarking
- **Fine-tuning & PEFT:** LoRA, QLoRA, 4-bit quantization, SFT training
- **Diffusion model adaptation:** SDXL LoRA, DreamBooth, BLIP-2 auto-captioning, CLIP evaluation
- **Computer vision:** background removal, image segmentation, alpha matting, mask refinement
- **Model compression:** structured pruning, knowledge distillation
- **LLM pipelines:** multi-stage routing, prompt engineering, NL2SQL
- **Embeddings:** semantic similarity, UMAP, nearest-neighbour retrieval, XGBoost

---

## License

MIT License. Free to use, adapt, and build upon with attribution.
