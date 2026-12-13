# FIN-01: knowledge distillation versus ordinary fine-tuning

**Result:** this matched three-seed experiment does not demonstrate a performance
advantage for knowledge distillation (KD). Ordinary cross-entropy fine-tuning
has a slightly higher mean external macro-F1 and accuracy; neither paired
interval excludes zero. This does not establish equivalence.

Executed on 2026-10-22; artifacts retrieved and independently verified on
2026-10-23. Private Kaggle kernel
[`fin01-kd-vs-ce-e17a61a`, version 2](https://www.kaggle.com/code/adebanjiadelowo/fin01-kd-vs-ce-e17a61a),
source commit `b86d98f540784510fdb1fe73a99a33ba6bd02033`.
The kernel name retains the initial protocol commit's short SHA; the execution
record and verified source archive identify the actual training code.

## Frozen comparison

Protocol: [`gpu_jobs/experiments/fin01_kd_vs_ce_v1.json`](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/gpu_jobs/experiments/fin01_kd_vs_ce_v1.json).
Both arms use the same FinBERT initialization with encoder layers 0, 1 and 11
removed, giving the same 9-layer, 88.22M-parameter student.

- Training seeds: 42, 43, 44; **split seed fixed at 42 for every run**.
- Train / validation / test: 1,629 / 182 / 453 PhraseBank examples.
- External evaluation: the same 2,388 finance tweets as the earlier FIN-01 run.
- Three epochs, batch 16, AdamW 2e-5, weight decay 0.01, identical LR schedule.
- KD: 0.7 temperature-scaled KL (T=3) + 0.3 cross-entropy. CE: cross-entropy only.
- Deterministic CUDA algorithms enabled; TF32 disabled; training RNG reset at
  the same point for each pair. Arm order alternates between seeds.
- Best epoch selected using validation macro-F1 only, earliest epoch on ties.
- The primary endpoint was fixed before execution: mean paired external
  macro-F1 difference, KD minus CE. No settings were changed after seeing results.

## Primary result: external tweets

| Training seed | KD selected epoch | CE selected epoch | KD macro-F1 | CE macro-F1 | KD minus CE | KD accuracy | CE accuracy |
|---|---|---|---|---|---|---|---|
| 42 | 2 | 1 | 0.6621 | 0.6579 | +0.0042 | 0.7299 | 0.7274 |
| 43 | 3 | 1 | 0.6538 | 0.6656 | −0.0118 | 0.7169 | 0.7303 |
| 44 | 2 | 2 | 0.6625 | 0.6644 | −0.0019 | 0.7349 | 0.7458 |
| Mean | | | **0.6595** | **0.6626** | **−0.0032** | **0.7272** | **0.7345** |

| Metric | Mean KD minus CE | Sample SD of paired seed differences | 95% paired-seed t interval |
|---|---|---|---|
| External macro-F1 (primary) | −0.00317 | 0.00809 | [−0.02326, +0.01693] |
| External accuracy | −0.00726 | 0.00855 | [−0.02851, +0.01399] |
| In-domain macro-F1 | +0.00656 | 0.00608 | [−0.00854, +0.02166] |
| In-domain accuracy | +0.00442 | 0.00584 | [−0.01009, +0.01892] |

The intervals use three independent training-seed differences (df=2), not
7,164 independent test observations. The same examples are evaluated repeatedly.
These intervals describe seed variation **conditional on these fixed datasets**;
they do not include uncertainty from drawing a new set of examples. With only
three seeds, the normality assumption for the paired differences cannot be
assessed reliably.

In-domain mean macro-F1 is 0.9726 (KD) versus 0.9660 (CE). Its small advantage
is uncertain and the PhraseBank test remains likely contaminated for the
pretrained teacher. The KD seed-42 external scores reproduce the earlier
single-seed FIN-01 scores exactly; this is score agreement, not a claim of
bit-identical weights.

## Interpretation and limitations

1. Retraining the layer-dropped student is effective, but the earlier comparison
   against an untrained student could not identify KD's contribution. The CE
   control now shows that the tested KD objective has no demonstrated advantage.
2. Both arms have identical architecture and compression. The earlier 19.4%
   parameter reduction follows from removing layers; it is not evidence of a
   KD-specific benefit. No new latency claim is made by this experiment.
3. Ordinary fine-tuning is a simpler competitive baseline here. This experiment
   does not prove it is superior or equivalent to KD, and cannot rule out modest
   improvements in either direction.
4. Three seeds, one small training dataset and one external dataset limit the
   conclusion. The external set was already used in the earlier FIN-01 study;
   it is not a fresh unseen benchmark for this follow-up.
5. Both arms use the same fixed optimizer settings; neither received a separate
   hyperparameter search. The comparison applies to this matched training budget.
6. Bearish/Bullish tweet labels approximate negative/positive sentiment. Any
   pretraining overlap outside the checked PhraseBank text remains unverified.

## Execution and resources

- Version 1 failed before training because Kaggle expanded the source `.tar.gz`
  during ingestion. The opaque `.bundle` correction preserves bytes for hashing.
- Version 2 completed all six runs with exit code 0 in **634.56 seconds**
  (10.58 minutes), within its reduced 1,760-second kernel cap.
- Tesla T4; peak GPU-0 memory **3,503 MiB**; GPU 1 remained idle (3 MiB).
- Python 3.13.15, torch 2.11.0+cu128, transformers 5.19.0, scikit-learn 1.6.1.
- Account quota snapshots span other projects' activity; their difference cannot
  be attributed to this experiment. The recorded kernel elapsed time is the
  experiment-specific runtime evidence.

## Evidence and reproduction

Machine-readable run record:
[`gpu_runs/FIN-01_kd_vs_ce_2026-10-22.json`](gpu_runs/FIN-01_kd_vs_ce_2026-10-22.json).
Summary, six per-run reports, source metadata, resource trace and compressed
text-free predictions:
[`results/kd_vs_ce_2026-10-22/`](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/01-financial-sentiment-distillation/results/kd_vs_ce_2026-10-22).
Eleven retrieved JSON artifacts matched their remote SHA-256 entries. The
independent verifier recalculated all six runs' accuracy and macro-F1, checked
matching labels/IDs/teacher predictions across runs, and reproduced every
aggregate paired-seed interval. Source text and checkpoints remain outside Git.

From the project directory, no model or GPU needed:

```bash
python scripts/verify_ablation.py \
  --summary results/kd_vs_ce_2026-10-22/ablation_summary.json \
  --predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz
```

Further experiments require a new resource approval. The present evidence
supports retaining CE fine-tuning as the default baseline; a stronger KD claim
would need broader datasets and more seeds under a predeclared comparison.
