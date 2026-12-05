# Matched LoRA and QLoRA on one T4

Run from the repository root. PEFT-07A runs LoRA, PEFT-07B runs QLoRA
and PEFT-07C runs both against one unquantized baseline. Use PEFT-07C for
reporting the matched comparison.

## Verify the inputs on CPU

```bash
export DATA_ROOT=/absolute/path/to/peft-data
bash gpu_jobs/fetch_data.sh PEFT-07C "$DATA_ROOT"
python 07-lora-qlora-finetuning/scripts/peft_job.py prepare \
  --csv "$DATA_ROOT/prompts.csv" \
  --revision 22551c88927cfa077acf46444b07521e8c9d6a22 \
  --output-dir "$DATA_ROOT/splits"
```

The expected counts are 1,783 training, 255 validation and 509 test prompts.
The manifest records split hashes and the shuffling seed. The source returned
HTTP 404 at both repository names on 2026-12-04. An archived copy can go at
`$DATA_ROOT/prompts.csv` if its SHA-256 matches
`55c509d8d0d620281bc89627da719ee83fd8a660ae4c4da3a9d84e71c0f359fc`.

Accept the Meta Llama license on Hugging Face and add `HF_TOKEN` to Kaggle's
secrets. Keep the token and gated files out of the notebook source and outputs.
The runner pins `meta-llama/Llama-3.2-1B-Instruct` to
`9213176726f574b556790deb65791e0c5aa438b6`.

## Execute on one T4 after stage approval

```bash
timeout 900 bash gpu_jobs/run_job.sh PEFT-07C
MODE=full APPROVED=yes bash gpu_jobs/run_job.sh PEFT-07C
```

The first command performs one optimizer update per adapter, validates and
reloads each adapter, then scores two validation prompts and generates an
eight-token sample. Retain the runtime, step timings, peak allocated VRAM,
configuration, validation metrics and checkpoints. Use the named run's wall
time and step timings to set the full-run deadline before executing the second
command under the approved hosted timeout.

Full runs train for 300 optimizer steps per adapter and select checkpoints on
validation loss. Evaluate the selected checkpoints once on the same frozen test
examples. The QLoRA report reuses the unquantized baseline from the LoRA report.
Retain both evaluation JSON files, run manifests, split hashes, the environment
record and the private adapter files. Hash the outputs with SHA-256.

## Republished snapshot protocol

The republished CC0 snapshot at revision `bac07e1fb14ece2b309260a7cafbd22ec32b1921`
contains 3,259 rows. The seed-42 split removes five normalized duplicates and
yields 2,278 training, 325 validation and 651 test examples. This protocol
retains the original model and experimental settings. Use the validation
set for smoke checks and checkpoint selection. The new test partition is
reserved for the final matched comparison.

```bash
revision=bac07e1fb14ece2b309260a7cafbd22ec32b1921
curl -fL "https://huggingface.co/datasets/fka/prompts.chat/resolve/$revision/prompts.csv" \
  -o "$DATA_ROOT/prompts-current.csv"
printf '%s  %s\n' \
  9b4198d07bd5820e7e775c5d779b14ec673b14a93f399449e2bc577a7efd30d0 \
  "$DATA_ROOT/prompts-current.csv" | shasum -a 256 -c -
python 07-lora-qlora-finetuning/scripts/peft_job.py prepare \
  --csv "$DATA_ROOT/prompts-current.csv" --revision "$revision" \
  --output-dir "$DATA_ROOT/republished-splits"
cmp "$DATA_ROOT/republished-splits/manifest.json" \
  07-lora-qlora-finetuning/protocols/republished-prompts-v1.json
```

The [frozen manifest](protocols/republished-prompts-v1.json) records the source
and split hashes. The shared GPU launcher still expects the original snapshot.

## Republished snapshot CUDA smoke

The private `peft07-validation-smoke-inputs` mount contains the verified
training and validation partitions plus the frozen metadata. The test
partition stays local. The staged launcher invokes
`scripts/kaggle_peft_smoke.py` with the audited runner and the committed
manifest. It verifies mount hashes and counts, trains one step per method,
checks the initialized NF4 layers for QLoRA, reloads both adapters, and
scores two validation examples.

The Kaggle kernel requires an attached `HF_TOKEN` secret with access to
the pinned gated Llama revision. Both CPU access checks on 2026-12-04
failed in Kaggle's secret service before querying Hugging Face. The
15-minute CUDA smoke has no measured timings.

After the secret was attached in the editor, saved CPU version `378074260`
confirmed HTTP 200 on the pinned model config. The subsequent submission
requested one T4 with a 900-second server timeout. Kaggle rejected the
submission because the account had reached its two-session batch GPU
limit, with 1.90 GPU hours remaining. No GPU version started and no smoke
metrics were generated.

On 2026-12-05 at 15:57 UTC, the staged launcher matched the committed
sources. It combines `scripts/kaggle_peft_smoke.py`, `scripts/peft_job.py`,
`gpu_jobs/requirements/peft07.txt` and the frozen manifest. Its SHA-256 is
`00dd08f804b2da63434874293d41366de38797193e78ff05c63eecb1f4bfbfdd`. The
local splits again matched the manifest hashes and counts of 2,278 training,
325 validation and 651 test examples. The private Kaggle input lists only
`manifest.json`, `train.jsonl` and `validation.jsonl`.

A live check found two batch sessions already running on T4 GPUs for an
unrelated project. That filled the account's two-session limit, so the
smoke waited for a free slot.

One slot opened at 17:46 UTC. The single approved attempt was pushed from
the artifacts directory at 17:46:44 UTC as kernel version 5, with a
900-second timeout and no retries.

```bash
kaggle kernels push -p peft-smoke-kernel --timeout 900 --accelerator NvidiaTeslaT4
```

Kaggle held version 5 in its queue for about 5 h 20 min, even after the
account had no other GPU sessions. Its status changed to `ERROR` between
23:05:58 and 23:06:59 UTC. The worker log spans 13.5 seconds. At 7.5
seconds, line 22 of the launcher (`UserSecretsClient().get_secret("HF_TOKEN")`)
received `HTTP Error 400: Bad Request` from Kaggle's secret service. The
run stopped before the split checks, dependency installation, model
download and training. It produced no timings, VRAM figures, adapters or
evaluation files. The log contains no credential. Kaggle does not expose
the GPU allocation time or the quota change through the CLI.

The saved CPU version `378074260` read the same secret after it was
attached in the editor. The CLI-pushed version 5 could not. Versions pushed
through the API probably do not inherit the editor's secret attachment.
This has not been verified. Two routes remain, each requiring new approval.
One is to run the GPU version from the Kaggle editor with `HF_TOKEN`
attached. The other is to adapt the launcher to read the token from
another secret store.

| Evidence (outside Git) | SHA-256 |
| --- | --- |
| `peft-smoke-gpu-v5/output/peft07-republished-smoke.log` | `ce94afbeaec57ed95fc7d855d43d824f98ff72ea3521e871accc1750ef18d053` |
| `peft-smoke-gpu-submit.log` | `9f63a426d0164658ea35fb237a28c2e8ae520a5d4ac64054c94432a51be661c7` |
| `peft-smoke-gpu-watch.log` (polls from 21:55 UTC) | `3ee64b59250e0cad82558b22673f140a90588c0697ac1be67ba44c8cd5eff4f4` |

The same code was then run from the Kaggle editor with `HF_TOKEN`
attached, on one T4 (image digest `fc720c15545e…`). The executed source
was the staged kernel plus the editor's `# %% [code]` line. The run was
first seen running at 23:15:48 UTC and ended with `ERROR` by 23:17:20 UTC.
Its worker log ends at 85.9 seconds. The secret was read, the split hashes
and counts passed, the mount had no test file, dependencies installed and
the gated model loaded at the pinned revision. LoRA adapter injection then
failed. PEFT 0.21.2 rejected the image's preinstalled torchao 0.10.0 with
`ImportError: Found an incompatible version of torchao`. No optimizer step
ran, and no QLoRA, timing, VRAM or adapter evidence exists.

The same error was reproduced on CPU with the tiny random model and
torchao 0.10.0 installed. Without torchao, the same path trained one step,
saved and reloaded the adapter, and scored validation examples. The
launcher now uninstalls torchao after installing the pinned requirements.
It also records the host's torch version. The rebuilt kernel is kept
outside Git in `peft-smoke-kernel-v2/kernel.py` (SHA-256
`136f60da3d8be8b981ed5410109044cc023d5db589423b77b53888e936567225`).
Pasted into the editor, it should hash to
`ae7d728a2a9bb92b62598bd2487a7b083cd71625edff564def1b396be166e90f`.
Another GPU attempt requires new approval.

| Evidence (outside Git) | SHA-256 |
| --- | --- |
| `peft-smoke-gpu-v6/output/peft07-republished-smoke.log` | `919d5baa05606931dd84c3666d6f6b0a436d48069d2af46d66b8f8a37f8dfdd9` |
| `peft-smoke-gpu-v6/output/peft07/manifest.json` | `a7e9cf095c0e5a780513097f72989a9fc5d49aea4be6ae45e01989bf66ce1cc0` |
| `peft-smoke-gpu-v6/code/peft07-republished-smoke.py` | `af277ce0d3c6ce4b6ee7834b22983d5251ae881b97d16d29e1837ebf8c02be88` |
| `peft-smoke-gpu-v6-watch.log` | `949f2ed8434ca7d890d9eed2a6def0467a49281a8947578dfa0ff59e39f5127d` |
