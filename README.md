# LLM Portfolio Projects

**Author:** Adebanji Oluwatimileyin Adelowo  
**GitHub:** [AdebanjiAdelowo](https://github.com/AdebanjiAdelowo)  
**Email:** adelowooluwatimileyin@gmail.com

---

A collection of end-to-end projects spanning large language models, computer vision, and generative AI: model optimization, NL2SQL pipelines, embedding-based systems, LangChain agents, RAG, evaluation frameworks, parameter-efficient fine-tuning, diffusion model adaptation, and image segmentation.


## Portfolio overview

This repository collects nine smaller projects across language models, generative AI and computer vision. They were built to explore different parts of the modern AI workflow, from model compression and natural-language-to-SQL systems to retrieval, fine-tuning, diffusion models and image segmentation.

The projects do not all have the same level of experimental evidence, so this repository should be read as a collection rather than as one unified benchmark. Some folders contain measured experiments, while others are primarily implementation demonstrations or prototypes.

For that reason, each project's result should stand on its own evidence. In particular, the absolute FinBERT accuracy has likely training-data overlap, the NL2SQL evaluation contains only a handful of demonstration queries, and the depth of held-out evaluation varies between projects. The technical sections below keep those results with their qualifications.

## Evidence at a glance

| | |
|---|---|
| **Scope** | Nine LLM, generative AI and computer vision projects |
| **Evidence** | Evaluation depth differs by project, from recorded held-out experiments to implementation demonstrations |
| **Important qualifications** | FinBERT absolute accuracy is optimistic because of likely training overlap; NL2SQL has only five demo queries; risk-engine labels are synthetic, and raw-field baselines outperform its embedding models; some projects have no recorded evaluation run |
| **How to read this repo** | Treat each numbered folder as a separate project; a result or validation claim does not transfer across the collection |

## Projects

| # | Project | Domain | Key Techniques |
|---|---------|--------|----------------|
| 01 | [Financial Sentiment Distillation](#01-financial-sentiment-distillation) | FinTech / NLP | Pruning, Knowledge Distillation |
| 02 | [Enterprise NL2SQL Pipeline](#02-enterprise-nl2sql-pipeline) | Data Engineering | Multi-stage LLM routing, Prompt Engineering |
| 03 | [Bank Customer Risk Engine](#03-bank-customer-risk-engine) | FinTech / ML | Embeddings, XGBoost, Classification, Multi-output Regression |
| 04 | [LLM-Powered Data Analyst Agent](#04-llm-powered-data-analyst-agent) | Analytics | LangChain Agents, Pandas DataFrame Agent |
| 05 | [Medical RAG Assistant](#05-medical-rag-assistant) | Healthcare / NLP | RAG, ChromaDB, Conversational Memory |
| 06 | [LLM Evaluation with LangSmith](#06-llm-evaluation-with-langsmith) | MLOps / Evaluation | Embedding Distance, LangSmith Tracing |
| 07 | [LoRA & QLoRA Fine-Tuning](#07-lora--qlora-fine-tuning) | Model Training | PEFT, LoRA, 4-bit Quantization |
| 08 | [Diffusion LoRA on Product Images](#08-diffusion-lora-fine-tuning-on-product-images) | Generative AI / CV | SDXL LoRA, DreamBooth, BLIP-2 Captioning |
| 09 | [Product Image Segmentation Pipeline](#09-product-image-segmentation-and-matting-pipeline) | Computer Vision | BiRefNet, U²-Net, FastAPI, Multi-model Benchmarking |

---

## 01 Financial Sentiment Distillation

**Folder:** `01-financial-sentiment-distillation/`

A full model compression pipeline applied to FinBERT, a BERT-based financial sentiment classifier. Starting from the 110M-parameter baseline, the model is first pruned using Taylor-gradient importance scoring, then a knowledge distillation step recovers the accuracy lost during pruning.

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

**Tech stack:** OpenAI API, pandas, matplotlib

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

An autonomous data analyst agent built with LangChain and OpenAI that analyzes datasets through natural language. The agent identifies correlations, generates charts, selects forecasting models, and produces predictions, all from plain English instructions.

**Key techniques:** LangChain `create_pandas_dataframe_agent`, agentic reasoning, multi-step tool use, completion vs. chat model comparison.

**Tech stack:** LangChain, LangChain Experimental, OpenAI, Pandas

---

## 05 Medical RAG Assistant

**Folder:** `05-medical-rag-assistant/`

A conversational medical assistant using Retrieval-Augmented Generation (RAG). Embeds a medical Q&A knowledge base into ChromaDB and routes queries through a LangChain ReAct agent, answering clinical questions with grounded, context-aware responses while maintaining conversation memory.

**Architecture:**
```
User Query → ReAct Agent → ChromaDB retrieval (medical) OR direct LLM (general) → Answer
```

**Tech stack:** LangChain, ChromaDB, OpenAI Embeddings, MedQuad dataset

---

## 06 LLM Evaluation with LangSmith

**Folder:** `06-llm-evaluation-langsmith/`

A systematic evaluation framework comparing LLM summarization quality using LangSmith tracing and cosine embedding distance. Benchmarks T5-base, fine-tuned T5, and OpenAI GPT on the CNN/DailyMail dataset, demonstrating the cost-quality tradeoff between open-source and proprietary models.

**Results:** the notebook links out to per-model LangSmith embedding-distance experiments rather than saving numeric scores locally, so no embedding-distance ranking is available to report here; the saved evaluation dataset is also only 3 articles.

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

A pipeline for background removal on e-commerce product images. Three segmentation models share a common `BaseSegmentationModel` interface, with an evaluation script (IoU, Dice, MAD, boundary F1) to compare them, and a FastAPI service intended to serve any of them. No evaluation run has been recorded in the repository yet, and as currently committed the FastAPI app fails to import (a missing `src.data` module) and only the BiRefNet model wrapper is actually implemented; U²-Net and MODNet are stubs.

**Architecture:**
```
Image → [Model: BiRefNet | U²-Net | MODNet]
      → Raw Mask → Optional CRF/GuidedFilter Refinement
      → RGBA Composite + Alpha mask
      → FastAPI endpoint (/segment, /health)
```

**Models compared:**

| Model | Architecture | Weights |
|-------|-------------|---------|
| BiRefNet | Swin-B transformer, bilateral reference | HuggingFace (`zhengpeng7/BiRefNet`) |
| U²-Net | Nested U-Net with RSU blocks | manual download |
| MODNet | Lightweight matting with semantic/detail/fusion branches | manual download |

**Key techniques:**
- Unified `predict(image) → float32 mask` interface across all models
- Resize-with-padding and undo-padding to preserve original aspect ratio
- Optional post-processing refinement (CRF / guided filter) via `--refine` flag
- `SegmentationPipeline` with load-once / call-many lifecycle for efficient batch inference
- FastAPI with module-level model cache (no reload per request)
- Quantitative evaluation script: IoU, Dice, MAD, Boundary F1, throughput (ms/img)

**Tech stack:** PyTorch, HuggingFace Transformers, FastAPI, OpenCV, scikit-image, BiRefNet, U²-Net, MODNet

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
