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

The rebuilt kernel was pasted into the editor and committed with
`HF_TOKEN` attached. The editor offered only a two-T4 accelerator. The
launcher pins `CUDA_VISIBLE_DEVICES=0` before importing torch and confirmed
that exactly one T4 was visible. The executed source hashed to
`136f60da3d8be8b981ed5410109044cc023d5db589423b77b53888e936567225`.
The run was first seen queued at 12:22 UTC on 2026-12-06 and started at
about 21:35 UTC. It completed with a worker time of 130.5 seconds. The
worker log ends at 135.6 seconds. Kaggle does not expose the GPU allocation
time or quota change through the CLI.

| Measurement | LoRA | QLoRA |
| --- | ---: | ---: |
| Train subprocess, including model load | 55.9 s | 19.5 s |
| Optimizer step | 6.89 s | 4.92 s |
| Peak allocated VRAM, training | 10.79 GB | 3.43 GB |
| Evaluation subprocess, including reload | 17.3 s | 15.6 s |
| Peak allocated VRAM, evaluation | 5.52 GB | 1.52 GB |
| Initialized NF4 `Linear4bit` layers | n/a | 112 |

Dependency setup took 16.1 seconds on torch 2.11.0+cu130. Both adapters
were reloaded from `best/` and scored on validation examples
`00a3eac691fb6a34` and `012a445e9cd55043`. Neither example ID is in the
test partition. Each adapter file holds 224 float32 tensors and 11,272,192
parameters. The log and outputs contain no credential.

| Evidence (outside Git, `peft-smoke-gpu-v7/`) | SHA-256 |
| --- | --- |
| `output/peft07/timings.json` | `2a7e970563677720134cb869acfc6a996fb6e7b4c888c3d5207e4c9c53323fca` |
| `output/peft07/lora/run_manifest.json` | `16c1962353acb3d39a15b6ba533cd365fe021f059cd040dc1fab253acc110aa4` |
| `output/peft07/qlora/run_manifest.json` | `2f34d85d716d20edd3ec3f1e71be2e94abc823be16514cd21e2055244724f055` |
| `output/peft07/lora/evaluation.json` | `0f735ff19de3529de64eac93ebde33b65e41803d530c2ce73403cccd1458f910` |
| `output/peft07/qlora/evaluation.json` | `dfdbb460562120888b99cfbdb11c249d205ed79a2ff410d6b6a6470d69775860` |
| `output/peft07/lora/best/adapter_model.safetensors` | `e16473e923252a67a8eae725ace7284c06c62f5f710553dfbb44939b666222b3` |
| `output/peft07/qlora/best/adapter_model.safetensors` | `c158ac4c4cc47850cccde94cdd18fc1f95d32af8dfe60b40db7f365d840d2b74` |
| `output/peft07-republished-smoke.log` | `8a96d4e7e6c752f01d4df9ad36f43a3a3736b0a10562f03ace953a8ffbbf4eb4` |
| `SHA256SUMS` (all files) | `e1bf76f616c0d90061d42b578c89b4d0a0e7b9c76d766d05a3e1e0a278899156` |

## Republished snapshot full run

`scripts/kaggle_peft_full.py` runs the matched full comparison on one T4
under a 9,900-second deadline that covers setup, both training runs and
both test evaluations. Kaggle editor runs cannot set a server-side timeout,
so the launcher enforces this deadline itself. It mounts the existing
training and validation dataset and a separate private
`peft07-test-sealed` dataset that contains only `test.jsonl`. Both methods
train from a scratch copy of training and validation that has no test
file. After both runs finish, the launcher writes `selection.json`, which
records each selected validation step and adapter hash. Only then does it
check the test hash and count, copy the test file into a separate scratch
directory and evaluate. QLoRA reuses the unquantized base scores from the
LoRA evaluation. The test file never enters `/kaggle/working`.

The kernel is built from the launcher, the runner, `gpu_jobs/requirements/peft07.txt`
and the frozen manifest. A CPU rehearsal with the tiny random model and the
real frozen splits completed both training runs, the selection record and
both 651-example test evaluations without copying the test file into the
outputs.

The one-step smoke measurements give an expected duration of about
6,200 seconds. That estimate covers 300 steps per method, six
325-example validations per method with checkpoints, both test
evaluations and setup. The deadline allows about 1.6 times that estimate.

The full run was committed from the editor at 04:22 UTC on 2026-12-07,
with `peft07-test-sealed` as the second input. It started at 04:23 UTC
and completed by 05:41 UTC. The executed source hashed to
`779ea6a35dadbe3ebda91a143a4aad3e7cd7eed8a2de6803c298f9ba69e5f4fc`.
The worker took 4,716 seconds, against an estimate of 6,200 seconds
and a deadline of 9,900 seconds. Dependency setup took 17 seconds,
LoRA training 2,505 seconds, QLoRA training 1,720 seconds, the LoRA
test evaluation 321 seconds and the QLoRA test evaluation 143 seconds.
Kaggle does not expose the GPU allocation time or the quota change
through the CLI.

Both training runs ended before either test evaluation began. The
selected adapters matched the hashes in `selection.json` at evaluation.
Both evaluations covered all 651 test IDs in manifest order. QLoRA
reported 112 initialized NF4 layers in training and on reload. No test
file appears in the outputs, and the outputs contain no credential. The
603 MB of outputs, including two retained checkpoints per method, stay
outside Git.

| Evidence (outside Git, `peft-full-run/`) | SHA-256 |
| --- | --- |
| `output/peft07-full/timings.json` | `956a64f3c96d4c4152d773eb166efe1178287bdbbe9a2fa16ea781bdf6210731` |
| `output/peft07-full/selection.json` | `9c9fffe56152ea15ac3cac5ac3460b0a5806ee15de5bb254de1ece5d218e4edc` |
| `output/peft07-full/lora/run_manifest.json` | `20fb20bc2def1b660268f56e0ea696d8c8b2a67de5c9002a4ffae543e1ef6afd` |
| `output/peft07-full/qlora/run_manifest.json` | `1188bf7976a922ced2bece5280162dd0c95939aeac96469d6f9f59033878632c` |
| `output/peft07-full/lora/evaluation.json` | `35da73b8e1f936cf51618f404b948cfde42f5adcafc216fab0adac7a77b6afca` |
| `output/peft07-full/qlora/evaluation.json` | `c690b63a8c88aa2eafc904243c23335429ca007d3d5d941f18782d2c8b9be7e1` |
| `output/peft07-full/lora/best/adapter_model.safetensors` | `93b00e267e4283d47b48264405ba17d51795a02e0326c60657408118d59a153d` |
| `output/peft07-full/qlora/best/adapter_model.safetensors` | `39415bd432ac579b6eef88b5bd2a84b7aac6d24fde4826ededf18f1d735d38a1` |
| `output/peft07-republished-smoke.log` | `c80ff21fa394d42eb15ff34b267eba1f177fbd1fb2fad1bcfca233dedb818b56` |
| `code/peft07-republished-smoke.py` | `779ea6a35dadbe3ebda91a143a4aad3e7cd7eed8a2de6803c298f9ba69e5f4fc` |
| `SHA256SUMS` (all files) | `81cf30aad560d5cd59ae5591edd1861444900edac5723c9078bfdc77810fefda` |

### Retention after the full run (2026-12-07)

The private Kaggle dataset `adebanjiadelowo/peft07-test-sealed` was
deleted after the full run, and Kaggle now refuses reads of it. The
local smoke output folders `peft-smoke-gpu-v5/`, `peft-smoke-gpu-v6/`
and `peft-smoke-gpu-v7/` were also removed. The SHA-256 values recorded
above for those folders remain as the record of what they held. The
full-run outputs in `peft-full-run/` are retained.

## Republished snapshot 600-step run

The 300-step run selected its final checkpoint, so the comparison was
repeated with 600 steps. `scripts/kaggle_peft_full.py` now passes every
training setting explicitly (`--max-steps 600`, warm-up 30, batch 4,
gradient accumulation 4, validation every 50 steps, two retained
checkpoints) and enforces a 12,000-second deadline. The sealed-test
protocol is unchanged. The splits were regenerated from the pinned CSV and
the manifest matched `protocols/republished-prompts-v1.json` byte for byte.
The private inputs were `peft07-600-trainval` (training, validation and
manifest) and `peft07-600-test-sealed` (`test.jsonl` only).

The kernel embeds `gpu_jobs/requirements/peft07.txt`, as the 300-step
kernel did. The same build recipe applied to the earlier launcher
reproduces the 300-step kernel hash. `bitsandbytes` has only a lower bound
in that file, so it resolved to 0.51.0 here and to 0.50.2 in the 300-step
run. The other recorded library versions match.

The run was committed from the editor at 11:44 UTC on 2026-12-12 and was
seen complete at 14:00:57 UTC. The worker took 8,148 seconds. Dependency
setup took 16 seconds, LoRA training 4,478 seconds, QLoRA training 3,222
seconds, the LoRA test evaluation 290 seconds and the QLoRA test
evaluation 133 seconds. `kaggle quota` reported 2.26 GPU hours used in a
week that had started at zero.

| Measurement | Base | LoRA | QLoRA |
| --- | ---: | ---: | ---: |
| Selected step | n/a | 250 | 250 |
| Best validation loss | n/a | 2.4566 | 2.4931 |
| Validation loss at step 600 | n/a | 2.5157 | 2.5475 |
| Test mean token NLL, 600 steps | 3.2606 | 2.4369 | 2.4714 |
| Test perplexity, 600 steps | 26.06 | 11.44 | 11.84 |
| Test mean token NLL, 300 steps | 3.2606 | 2.4494 | 2.4838 |
| Test perplexity, 300 steps | 26.06 | 11.58 | 11.99 |

Validation loss rose after step 250 for both methods, so more steps at
these settings are not useful. The cosine schedule spans the full step
count, so the two runs follow different learning rates and step 250 is not
the same checkpoint in both. The 600-step choice was motivated by the
300-step validation curve. The test partition has now been scored in two
runs. Further tuning should rely on validation only.

Both training runs ended before either test evaluation began. The
downloaded adapters match `selection.json`. Both evaluations covered all
651 test IDs in manifest order, and the base scores equal those of the
300-step run. QLoRA logged 112 initialized NF4 layers in training and on
reload. No test file or Hugging Face token appears in the outputs. The
603 MB of outputs stay outside Git.

| Evidence (outside Git, `peft-full-run-600/`) | SHA-256 |
| --- | --- |
| `output/peft07-full/timings.json` | `2fd9b31abfd9fe03e2d35f549b1f1556dd028e5d35fd5dd6590f59bbae70a819` |
| `output/peft07-full/selection.json` | `9f631ccb4424726abb02327848afd7a81bd7a151e1cfbbb6e6078cfd2c15a41f` |
| `output/peft07-full/lora/run_manifest.json` | `7e6c95dfb57d4ef74b8a91a927299bf8844668083a233d552503d6200c15b976` |
| `output/peft07-full/qlora/run_manifest.json` | `4a745fd8a309da5433f6cb43b30d429f253de647ae59314069844e6c8e9fa68d` |
| `output/peft07-full/lora/evaluation.json` | `33191afd7a34151c22c0ee83c88c5fe9a26298b88c4c03f955b6e0407cb2723a` |
| `output/peft07-full/qlora/evaluation.json` | `67518a51f43fadca08026c8867e900bbcf8e6ec60647f450b9696a9f1568cccf` |
| `output/peft07-full/lora/best/adapter_model.safetensors` | `3e0a4497d190e63a3012afa17048f5cee4f89772d0dfb2a30b345753dc3b9a05` |
| `output/peft07-full/qlora/best/adapter_model.safetensors` | `54cfe32764963b21e7818c7503af3de548e581189eb36058580512d8703a7058` |
| `output/peft07-republished-smoke.log` | `06558d1f8921c435199566bec8ea2df4cab7fa241f7ab34faaee8718038a927a` |
| `code/peft07-republished-smoke.py` | `91acf395cf38fb1d34e4ec724ea1e6dfc853672b6e06898a0a08813d3fe7f525` |
| `SHA256SUMS` (all files) | `045bd53a5740a9313f1d8a62f43d8364a223bef2d12f26e4122b974d1781e327` |

### Retention after the 600-step run (2026-12-12)

The private Kaggle datasets `adebanjiadelowo/peft07-600-trainval` and
`adebanjiadelowo/peft07-600-test-sealed` were deleted after the run, and
Kaggle now refuses reads of both. The pinned CSV and the three splits are
retained locally in `peft-full-run-600/data/`, and their hashes matched the
frozen manifest just before the deletion. Rerunning the kernel requires
uploading both inputs again. The outputs in `peft-full-run-600/` and
`peft-full-run/` are retained.
