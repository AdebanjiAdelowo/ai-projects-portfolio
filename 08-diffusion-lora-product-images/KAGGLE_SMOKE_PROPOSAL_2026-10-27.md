# Subject-identity pipeline smoke proposal

Status: proposed, not approved or executed. The owner selected one adapter per
object as the research task. That selection does not authorize GPU execution,
model downloads, or uploading a private input bundle.

## Requested execution envelope

- Platform: free Kaggle T4×2 allocation, one process using GPU 0 only. The two
  devices have separate memory; this proposal does not assume pooled memory.
- Cash budget: $0; no paid fallback. Stop if free capacity is unavailable.
- Total session allowance: 45 minutes, including setup, download, training and
  generation. Conservatively allow 1.5 allocated GPU-hours for two devices.
- Subject: development-only `robot_toy`, five CC BY source photos, 2,571,169 bytes.
  Verify against the frozen registry before uploading or processing.
- Model: SDXL base at `462165984030d82259a11f4367a4eed129e94a7b`.
  The selected fp16 snapshot files total **6,941,187,536 bytes** (6.94 GB decimal,
  6.46 GiB). Download only on Kaggle, not on the Mac. The plan records file sizes,
  weight SHA-256 values and the model API metadata source. License metadata says
  `openrail++`; retain the upstream license and applicable notices with artifacts.
- Resource preflight: at least 12 GiB free GPU 0 memory, 12 GiB available host RAM,
  and 16 GiB free disk before staging. These are admission requirements, not
  measured peak-use guarantees. Limit retained outputs to 2 GiB.
- Four initial optimizer steps, checkpoint every two steps; resume checkpoint 2
  to step 4 in a separate output directory: six updates executed in total.
- Resolution 512, rank/alpha 4, batch/accumulation 1, seed 42, fp16 base with fp32
  VAE, frozen text encoders, no random flips and no generation during training.
- Two prompt indices (0 and 1), noise seed 0, one image per prompt per condition,
  two denoising steps: four generated images total, base and adapted paired.

The quota observation on 2026-10-27 was 21.66 GPU-hours remaining. It is shared,
can change, and is not a reservation. Kaggle availability and session startup time
are not guaranteed. Platform references: [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)
and [Kaggle accelerator announcement](https://www.kaggle.com/discussions/product-announcements/735239).

## Prepared and checked locally

`configs/identity_kaggle_smoke_v1.json` is the trainer configuration (JSON is valid
YAML). `configs/identity_kaggle_smoke_plan_v1.json` records the bounded proposal
and selected model files. Run the lightweight specification check from this
project directory:

```sh
python scripts/identity_smoke_preflight.py
```

This does not import a model, download files or launch training. The optional
`--host` mode requires an explicitly approved Kaggle host and
`DIFF08_SMOKE_APPROVED=yes`; that flag is an accidental-execution guard, not proof
of owner consent. Trainer components now support the pinned fp16 variant and
offline loading. Non-finite losses abort before backward; non-finite adapters
are refused before export. Paired inference accepts the same revision, variant,
offline policy and image resolution for both conditions.

Offline verification: 86 passed, one torch-dependent module skipped; the training
smoke test was deliberately excluded. CI lint and `git diff --check` passed.
Synthetic loader tests verify argument forwarding, not real SDXL compatibility.

## Execution preparation remaining after approval

No Kaggle kernel, private dataset, dependency environment or remote execution
has been created for this proposal. After specific owner approval:

1. Build and review a private bundle containing project code, locked dependencies,
   the five verified source photos, attribution, metadata and the two paired
   prompt lists. Do not include final subjects, credentials or other datasets.
2. Prepare a project-specific environment using the existing dependency pins;
   verify compatibility with the host CUDA runtime before model download. Record
   the actual Python, torch, CUDA and package versions. Do not silently upgrade.
3. Wrap the entire workload in a 2,700-second timeout, including staging and
   download. Set CUDA visibility to GPU 0. Check quota and resource availability.
4. Stage only the listed pinned model files and verify their recorded integrity.
   Keep model loading offline thereafter. Run the four-step training profile,
   then resume checkpoint 2 into a fresh directory with the same step-4 ceiling.
5. Run paired inference with explicit `--base_revision`, `--weight_variant fp16`,
   `--local-files-only`, `--resolution 512`, `--steps 2`, `--num_images 1` and
   `--seed 0`, using the two frozen prompts and a new `--run_dir`.
6. Verify checkpoint restoration and completed step counts, finite artifacts,
   adapter loading, image count, paired seeds, manifests and hashes. Preserve
   logs and failure evidence. Record measured wall time and resource peaks.

The hosted wrapper and upload manifest still need preparation; this document is
not a claim that end-to-end hosted execution has been tested. Stop on timeout,
OOM, NaN, hash mismatch or preflight failure; no automatic retries or parameter
changes. Interrupted evidence is incomplete and cannot support success claims.

## Interpretation

Even a passing smoke run only establishes that this bounded pipeline executes
and restores a checkpoint. Four-step adapters and two-step images cannot support
quality, identity preservation or memorization claims. Development controls,
full training budgets and final-subject evaluation remain separate decisions.
