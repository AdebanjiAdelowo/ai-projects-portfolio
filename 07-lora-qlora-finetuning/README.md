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
snapshots. The matched CUDA measurements and held-out comparison require a
hosted run.
