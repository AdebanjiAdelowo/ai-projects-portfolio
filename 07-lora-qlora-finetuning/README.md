# 07: Efficient LLM Fine-Tuning with LoRA & QLoRA

**Author:** Adebanji Oluwatimileyin Adelowo

## Overview
A hands-on implementation of parameter-efficient fine-tuning (PEFT) techniques, LoRA and QLoRA, applied to large language models. Demonstrates how to fine-tune billion-parameter models on consumer hardware by training only a small fraction of parameters, with and without 4-bit quantization.

## Key Skills Demonstrated
- LoRA: low-rank adapter injection, rank selection (`r`), target module configuration
- QLoRA: 4-bit NF4 quantization with double quantization to reduce GPU memory footprint
- PEFT library integration with Hugging Face Transformers
- Before/after inference comparison to validate fine-tuning impact
- Parameter-efficient training: <1% of model weights trained

## Tech Stack
| Component | Library |
|---|---|
| Base models | Llama-3.2-1B (LoRA), Meta-Llama-3-8B (QLoRA) |
| Fine-tuning | PEFT (LoRA adapters) |
| Quantization | BitsAndBytes (4-bit NF4) |
| Training | Hugging Face Trainer / SFTTrainer (trl) |
| Dataset | `fka/awesome-chatgpt-prompts` |

## Notebooks
| Notebook | Description |
|---|---|
| [lora_finetuning.ipynb](notebooks/lora_finetuning.ipynb) | LoRA fine-tuning of Llama-3.2-1B: full-precision adapter training |
| [qlora_finetuning.ipynb](notebooks/qlora_finetuning.ipynb) | QLoRA fine-tuning of Llama-3-8B: 4-bit quantized model + LoRA adapters |

## Setup
```bash
pip install -r requirements.txt
```

Requires a Hugging Face account with access to Meta-Llama models. Set your token:
```
HUGGINGFACE_TOKEN=your-hf-token
```

## Key Concepts

### LoRA
Injects trainable low-rank matrices `A` and `B` alongside frozen weight matrix `W`:
```
W' = W + α · (A · B)   where A ∈ R^(d×r), B ∈ R^(r×k), r << d,k
```
Only `A` and `B` are trained, typically <1% of total parameters.

### QLoRA
Extends LoRA by first quantizing `W` to 4-bit NF4 format, reducing GPU memory by ~4×, then applying LoRA adapters in full precision. Enables fine-tuning 7B+ models on a single 16GB GPU.

## CPU-only held-out evaluation workflow

Before GPU training, create a reproducible prompt-group split from JSONL
records containing `id`, `prompt`, and `reference`:

```bash
cd 07-lora-qlora-finetuning
python heldout_eval.py split --input data/prompts.jsonl \
  --output-dir data/splits --seed 42
```

Identical normalized prompts remain in the same split. Freeze the test file
before selecting hyperparameters or adapters. Train only with the train split,
and use a separate validation set for tuning where feasible.

On Kaggle, Colab, or Lightning AI, generate predictions for **all** held-out
examples from the base model and both adapters. Use JSONL records with
`predictions` mapping `base`, `lora`, and `qlora` to generated text. Then score
those frozen predictions locally without loading model weights:

```bash
python heldout_eval.py score --input outputs/heldout_predictions.jsonl \
  --output outputs/heldout_metrics.json
```

This score is **reference token F1**, a lexical diagnostic, not instruction
following success, truthfulness, or model quality. The LoRA and QLoRA notebooks
currently use different base model sizes, so their raw scores cannot isolate
the effect of quantization. Compare identical base checkpoints and evaluation
conditions before attributing differences to the fine-tuning method.

No held-out model scores, training success, or GPU resource usage are claimed
until remote experiments actually finish. See [GPU_RUNBOOK.md](GPU_RUNBOOK.md).
