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

## Held-out comparison on one Tesla T4

Each method was trained twice, for 300 and for 600 optimizer steps. All runs
used an effective batch of 16 prompts, a learning rate of 2e-4 with 30 warm-up
steps, cosine decay to zero at the final step, and seed 42. Validation loss on
all 325 validation prompts was computed every 50 steps and selected the adapter
checkpoint. The selected adapters were frozen by hash before each run read the
651 test prompts.

| Test partition, 651 prompts, 126,883 tokens | Selected step | Mean token NLL | Perplexity |
| --- | ---: | ---: | ---: |
| Frozen base, unquantized | n/a | 3.261 | 26.06 |
| LoRA, 300 steps | 300 | 2.449 | 11.58 |
| QLoRA, 300 steps | 300 | 2.484 | 11.99 |
| LoRA, 600 steps | 250 | 2.437 | 11.44 |
| QLoRA, 600 steps | 250 | 2.471 | 11.84 |

| Paired per-prompt difference in token NLL | Mean | 95% bootstrap interval | Prompts improved |
| --- | ---: | --- | ---: |
| LoRA minus base, 300 steps | -0.899 | -0.933 to -0.867 | 100.0% |
| QLoRA minus base, 300 steps | -0.866 | -0.900 to -0.835 | 99.8% |
| QLoRA minus LoRA, 300 steps | +0.033 | +0.030 to +0.035 | 13.5% |
| LoRA minus base, 600 steps | -0.910 | -0.944 to -0.878 | 100.0% |
| QLoRA minus base, 600 steps | -0.877 | -0.912 to -0.845 | 100.0% |
| QLoRA minus LoRA, 600 steps | +0.033 | +0.030 to +0.036 | 14.6% |

Both adapters strongly improve the fit to held-out prompt text. QLoRA gives up
a small but consistent 0.033 nats per token against LoRA at both training
lengths. In return it trains faster on this GPU and needs much less memory.

| Validation loss | LoRA, 300 steps | LoRA, 600 steps | QLoRA, 300 steps | QLoRA, 600 steps |
| --- | ---: | ---: | ---: | ---: |
| Step 200 | 2.483 | 2.483 | 2.518 | 2.518 |
| Step 250 | 2.472 | **2.457** | 2.507 | **2.493** |
| Step 300 | **2.469** | 2.468 | **2.503** | 2.505 |
| Step 400 | n/a | 2.474 | n/a | 2.507 |
| Step 600 | n/a | 2.516 | n/a | 2.548 |

Doubling the training length lowered test NLL by only about 0.012 nats per
token for each method. Validation loss reached its minimum at step 250 and then
rose, which indicates overfitting in later steps. The gain does not come from
the extra steps themselves. The cosine schedule is stretched over 600 steps, so
the learning rate is still high at step 250. Each configuration was trained
with one seed, so this small difference is not separated from run-to-run
variation. The bootstrap intervals cover variation across prompts only.

| Training cost on one T4 | LoRA, 300 steps | LoRA, 600 steps | QLoRA, 300 steps | QLoRA, 600 steps |
| --- | ---: | ---: | ---: | ---: |
| Median optimizer step | 6.86 s | 6.21 s | 5.03 s | 4.74 s |
| Training, including model load and validation | 2,505 s | 4,478 s | 1,720 s | 3,222 s |
| Peak allocated VRAM, training | 11.27 GB | 11.27 GB | 4.92 GB | 4.92 GB |
| Peak allocated VRAM, test evaluation | 8.17 GB | 8.17 GB | 3.73 GB | 3.73 GB |

The 300-step runs used bitsandbytes 0.50.2 and the 600-step runs used 0.51.0.
LoRA kept the frozen weights in float32 because the T4 lacks native
bfloat16. That choice makes the memory gap larger than it would be on a
GPU with native bfloat16. The metric measures fit to the style of the prompt
dataset. It does not measure instruction following or response quality.
