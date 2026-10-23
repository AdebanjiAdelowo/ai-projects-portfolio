# FIN-01: matched KD versus ordinary fine-tuning

Owner approved proceeding with this comparison, then requested continuation.
Frozen machine-readable protocol: `gpu_jobs/experiments/fin01_kd_vs_ce_v1.json`.
Completed: six runs on 2026-10-22, independently verified on 2026-10-23. Results: [FIN01_KD_VS_CE_RESULTS_2026-10-22.md](FIN01_KD_VS_CE_RESULTS_2026-10-22.md). The frozen protocol below was not changed after results were observed.

Six sequential runs on one Kaggle T4: training seeds 42, 43, 44, each with
KD (alpha 0.7, temperature 3) and cross-entropy-only (alpha 0). Both start
from the identical pretrained FinBERT with layers 0, 1 and 11 removed.

The data split seed is fixed at 42 independently of training seed. Each run
uses 1,629 training examples, 182 validation examples, three epochs, batch 16,
AdamW 2e-5, weight decay 0.01 and the same LR schedule. The best checkpoint is
chosen on validation macro-F1, with the earliest epoch breaking ties. CUDA
deterministic algorithms are enabled, TF32 disabled and training RNG reset
immediately before optimization. Arm order alternates between seeds.

Primary endpoint: mean paired KD-minus-CE external tweet macro-F1 over the
three seeds. Report each seed's result, sample SD and a 95% paired-seed t
interval (df=2). This interval is conditional on the fixed dataset and has low
precision with three seeds; it does not prove equivalence. Test accuracy,
in-domain macro-F1 and accuracy are secondary. The same external set has
already been evaluated in FIN-01, so this is a fixed follow-up comparison,
not a new unseen benchmark. No tuning based on its results is planned.

The summary must verify identical split hashes, hyperparameters and example
order across all runs and recalculate metrics from per-example predictions.
A text-free label/prediction artifact permits independent reanalysis. No
source dataset text or checkpoints will be committed.

Resource plan: 47 GiB local disk free, 33% memory free at preflight; local
execution limited to 32-example CPU smoke tests. Cloud run requires at least
12 GiB free disk and 12 GiB free VRAM; expected output about 8-10 GiB, peak
VRAM about 3-4 GiB based on the earlier full run. Training subprocesses share
a 1,560-second deadline, with a 1,800-second kernel hard timeout. Expected
runtime 20-25 minutes; timeout/failure is reported without silently expanding
the budget. No other project or shared cache is modified.
