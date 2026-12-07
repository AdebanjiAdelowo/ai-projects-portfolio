# Matched LoRA and QLoRA for Llama 3.2

**Author** Adebanji Oluwatimileyin Adelowo

The experiment compares low-rank adapters on the same Llama 3.2 1B Instruct
checkpoint. LoRA uses frozen unquantized weights. QLoRA loads those weights
in 4-bit NF4 with double quantization. Both use the same tokenizer, rank,
target modules, training schedule and prompt template.

The pinned CC0 `fka/prompts.chat` snapshot contains prompts. Training minimizes
causal next-token loss on those prompts. Validation loss selects the adapter
checkpoint. The test protocol reports token-weighted negative log likelihood
and a paired bootstrap interval over per-prompt differences against the same
frozen base. These measures describe fit to prompt text. Instruction following
and response quality require separate evaluation. Exact prompt deduplication
can leave paraphrases in different partitions.

The original snapshot specifies 1,783 training, 255 validation and 509
test prompts. The accessible republished snapshot yields 2,278 training,
325 validation and 651 test prompts with the same seed and deduplication
rule. These are separate dataset revisions. The
[frozen manifest](protocols/republished-prompts-v1.json) records the
republished CSV and partition hashes.

The [GPU runbook](GPU_RUNBOOK.md) lists the reproduction commands for both
snapshots.

## CUDA smoke on one Tesla T4

A paired smoke ran one optimizer update per method on the republished
training partition, with an effective batch of 16 prompts of up to 256
tokens. Each adapter was saved, reloaded and scored on two validation
prompts. The QLoRA model contained 112 initialized NF4 `Linear4bit` layers.
The T4 lacks native bfloat16, so LoRA kept the frozen weights in float32
and QLoRA computed in float16. The host used torch 2.11.0+cu130,
transformers 5.19.0, PEFT 0.21.2 and bitsandbytes 0.50.2.

| Measurement | LoRA | QLoRA |
| --- | ---: | ---: |
| Trainable parameters | 11,272,192 | 11,272,192 |
| Optimizer step time | 6.89 s | 4.92 s |
| Peak allocated VRAM, training | 10.79 GB | 3.43 GB |
| Peak allocated VRAM, evaluation | 5.52 GB | 1.52 GB |

Each value comes from a single step. It includes first-step CUDA warm-up
and sets a planning bound, not a throughput estimate. The two-prompt
validation scores only show that the evaluation path works. The smoke
did not use the held-out test partition.
