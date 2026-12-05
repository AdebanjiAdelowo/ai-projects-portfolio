# Financial Sentiment Distillation

**Author:** Adebanji Oluwatimileyin Adelowo  
**Domain:** FinTech / NLP / Model Compression

---

## Overview

This project implements a full model compression pipeline on **FinBERT** (`ProsusAI/finbert`), a BERT model further pre-trained on financial text and fine-tuned for 3-class sentiment classification (positive / negative / neutral) on the Financial PhraseBank (Araci, 2019).

The goal is to produce a significantly smaller and faster model without sacrificing accuracy, using two complementary techniques:

1. **Structural Pruning**, remove unimportant attention heads and entire encoder layers
2. **Knowledge Distillation**, train the pruned model to mimic the original's soft output distributions

### Why this matters
Deploying 110M-parameter transformer models in production is expensive. This pipeline shows how to compress a model by ~19% in parameter count while **recovering almost all of the accuracy lost to pruning** through distillation, a technique used by major AI labs in building smaller model families.

---

## Pipeline

```
FinBERT (110M params, baseline)
        │
        ▼
  [Notebook 02] Taylor-Gradient Head Pruning
        │   Importance score: |W × ∇W L|
        │   Zeroes output projection of least-important heads
        ▼
  [Notebook 02] Activation-Norm Layer Dropping
        │   Importance score: mean ||hidden state|| per layer
        │   Removes 3 least-important encoder layers
        ▼
  Pruned Student (88M params)
        │
        ▼
  [Notebook 03] Knowledge Distillation
        │   Loss: α·T²·KL(student‖teacher) + (1-α)·CE(student, y)
        │   T=3, α=0.7, teacher frozen
        ▼
  Distilled Student (88M params, accuracy recovered)
```

---

## Results

Measured on the `financial_phrasebank` test split (453 sentences), from the saved `baseline_results.json`, `pruning_results.json`, and `kd_results.json` outputs:

| Model | Accuracy | Weighted F1 | Params | Size |
|-------|----------|-------------|--------|------|
| Baseline FinBERT | 97.57% | 0.9761 | 109.48M | 417.67 MB |
| Head Pruned (30% of heads) | 95.36% | 0.9530 | 109.48M | 417.67 MB |
| Layer Dropped (3 layers) | 61.81% | 0.4804 | 88.22M | 336.55 MB |
| **Distilled Student** | **96.91%** | **0.9691** | **88.22M** | **336.55 MB** |

**Likely test-set overlap.** `ProsusAI/finbert` was fine-tuned on the Financial PhraseBank, and the 453-sentence test split here is a random 20% of that dataset's `sentences_allagree` subset, so most test sentences were probably seen during the baseline's fine-tuning (the model's exact training split is not reproduced here). If so, the pruned and distilled models inherit that exposure through the baseline weights and the distillation targets. The absolute accuracies are therefore optimistic and are not an independent test; the finding is the relative effect of the compression steps (layer dropping 97.57% to 61.81%, distillation back to 96.91%) on the same split. An independent evaluation would need a baseline fine-tuned only on this project's training split, or test data outside the Financial PhraseBank.

**Full distillation run (Kaggle T4, 2026-10-20).** `scripts/distill.py` was run once with the
frozen protocol: 3 epochs, the epoch chosen on a 182-sentence validation split, and test and
external tweets each scored once. Details are in
[`docs/audits/FIN01_RESULTS_2026-10-20.md`](../docs/audits/FIN01_RESULTS_2026-10-20.md).
95% bootstrap CIs:

| Model | In-domain test accuracy (n = 453) | External tweets accuracy (n = 2,388) | External macro-F1 | Params | Disk | T4 ms/sample (batch 32) |
|---|---|---|---|---|---|---|
| FinBERT teacher | 0.976 [0.960, 0.989] | 0.725 [0.707, 0.743] | 0.668 [0.646, 0.689] | 109.48M | 417.67 MB | 4.03 |
| Layer-dropped, not retrained | 0.618 | 0.657 | 0.275 | 88.22M | 336.55 MB | 2.85 |
| Distilled student | 0.982 [0.969, 0.993] | 0.730 [0.712, 0.748] | 0.662 [0.640, 0.684] | 88.22M | 336.55 MB | 2.76 |

- **Teacher vs student:** the student is not distinguishable from the teacher.
  - Externally: accuracy difference +0.005 [−0.010, +0.020], macro-F1 −0.006 [−0.024, +0.013],
    McNemar p = 0.60.
  - In-domain: McNemar p = 0.58.
- **Reproduces the table above:** the teacher (97.57%) and the layer-dropped model (61.81%)
  match exactly. This run's student differs from the README's 96.91% only within that interval.
- **Generalisation:** both models lose about 25 points on independent tweets, so the in-domain
  figures should not be read as generalisation.
- **Size and speed:** the student is 19.4% smaller and 1.46× faster at batch 32 (1.27× at
  batch 1) on a T4.
**Matched KD versus ordinary fine-tuning.** Across training seeds 42, 43 and 44,
using the same fixed splits, initialization, three-epoch budget and validation
selection, external macro-F1 averaged **0.6595 with KD** and **0.6626 with
cross-entropy-only fine-tuning**. The paired KD-minus-CE difference was
−0.0032, with a 95% seed-based interval of [−0.0233, +0.0169]. This experiment
shows no demonstrated KD advantage; it does not establish equivalence. The
interval measures training-seed variation on this fixed dataset. See the
[matched comparison](../docs/audits/FIN01_KD_VS_CE_RESULTS_2026-10-22.md) for
all six results, protocol and limitations.

 `ProsusAI/finbert`
(revision `4556d13`) was scored on the 2,388-tweet validation file of
[`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
(MIT, revision `ccbe24d`), finance tweets from a different source and period than the PhraseBank.
None of them occurs in the project's PhraseBank training data after text normalization, and there
are no duplicates within the set. The dataset's Bearish/Bullish/Neutral labels describe market
direction, which is close to but not the same as negative/positive/neutral sentiment.

| Model on external tweets (n = 2,388) | Accuracy | Macro-F1 |
|---|---|---|
| Always "neutral" | 0.656 | 0.264 |
| Baseline FinBERT | 0.725 [0.707, 0.742] | 0.668 [0.646, 0.689] |
| Distilled student (full run, 2026-10-20) | 0.730 [0.712, 0.748] | 0.662 [0.640, 0.684] |

95% bootstrap intervals over tweets (2,000 resamples). Per-class F1: positive 0.60, negative 0.60,
neutral 0.80. Against the 97.57% in-domain figure, this is the size of the gap the overlap caveat
above warns about, and it is the number to compare a distilled student against
(`results/results_external_twitter_finbert_v1.json`). Reproduce:

```bash
curl -L -o sent_valid.csv https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/ccbe24de388e287beb92dd393a335c376b350ac3/sent_valid.csv
python scripts/predict_sentiment.py --csv sent_valid.csv --label-map twitter-fin \
  --model ProsusAI/finbert --model-revision 4556d13015211d73dccd3fdd39d39232506f3e43 \
  [--student-model distilled_model/] --output outputs/twitter_valid.csv
python external_holdout_eval.py --csv outputs/twitter_valid.csv \
  --training-texts phrasebank_allagree.csv --output outputs/twitter_valid_eval.json
```

The distilled result comes from a single distillation epoch: `03_Knowledge_Distillation.ipynb` uses 1 epoch on CPU and 3 on a GPU, and the saved run used 1.

Dropping 3 encoder layers cuts accuracy sharply (97.57% to 61.81%); distillation recovers nearly all of it (96.91%, 0.66pp below the uncompressed baseline) while keeping the ~19% reduction in parameters and model size. Head pruning alone (zeroing low-importance attention heads without removing them structurally) does not reduce parameter count or size, only the layer-dropping step does.

![Accuracy, weighted F1, model size and per-sample inference time for the four pipeline stages](full_pipeline_comparison.png)

*The four stages side by side, plotted from the saved result JSON files. The inference-time panel
is a single measurement per model: the distilled student and the layer-dropped model have the same
architecture but different recorded times (13.38 and 9.32 ms/sample), so read the latency
differences as indicative only.*

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_Baseline_Evaluation.ipynb` | Load FinBERT, evaluate on `financial_phrasebank` (all_agree split), save baseline metrics and data splits |
| `02_Model_Pruning.ipynb` | Taylor-gradient attention head pruning + activation-norm layer dropping, save pruned student model |
| `03_Knowledge_Distillation.ipynb` | Pre-compute teacher logits, run KL+CE distillation training, benchmark and save distilled model |

**Run in order**, each notebook saves artifacts loaded by the next.

---

## Dataset

**financial_phrasebank** (`sentences_allagree` split)  
- ~2,264 financial sentences labelled by domain experts  
- Labels: the dataset's integer labels (0 negative, 1 neutral, 2 positive) are remapped to FinBERT's label ids (0 positive, 1 negative, 2 neutral)  
- Split: 80% train / 20% test

---

## Key Concepts

**Taylor-Gradient Importance (Head Pruning)**  
Approximates the loss increase caused by removing a parameter:  
`importance(W) = |W × ∇_W L|`  
Heads with the lowest scores have their output projection zeroed.

**Activation-Norm Importance (Layer Dropping)**  
Layers whose hidden states have consistently small norms contribute little to the representation, these are removed entirely.

**Knowledge Distillation Loss**  
`L = α · T² · KL(σ(z_s/T) ‖ σ(z_t/T)) + (1−α) · CE(z_s, y)`  
- T=3 softens the teacher distribution, revealing inter-class relationships  
- α=0.7 weights soft loss higher than hard labels  
- Teacher logits are cached before training to eliminate teacher forward passes from the loop

---

## Requirements

```bash
pip install -r requirements.txt
```

A GPU (e.g. Colab T4) is recommended for Notebook 3. Notebooks 1 and 2 run comfortably on CPU.

---

## Project Structure

```
01-financial-sentiment-distillation/
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_Baseline_Evaluation.ipynb
    ├── 02_Model_Pruning.ipynb
    └── 03_Knowledge_Distillation.ipynb
```

Artifacts written by the notebooks:
- committed: `baseline_results.json`, `pruning_results.json`, `kd_results.json` and the PNG charts (confusion matrix, head/layer importance, training curves, pipeline comparison)
- gitignored: `data_splits.pkl`, `student_model/`, `distilled_model/`

Note on `pruning_results.json`: its `n_layers_remaining` field is mislabelled. The notebook writes the number of layers dropped there (3); the layer-dropped model keeps 9 of the 12 encoder layers, as the notebook output and the 88.22M parameter count confirm.
