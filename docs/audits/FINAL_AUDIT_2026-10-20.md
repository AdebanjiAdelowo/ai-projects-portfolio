> **2026-12-13 update (Project 07):** the matched LoRA/QLoRA comparison completed on one Kaggle T4 at 300 and 600 steps. Test mean token NLL on 651 held-out prompts at 600 steps: base 3.261, LoRA 2.437, QLoRA 2.471; QLoRA minus LoRA +0.033 [+0.030, +0.036]. One seed per configuration; the metric measures fit to prompt text only. See [the project README](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/07-lora-qlora-finetuning/README.md). The Project 08 eyewear pilot is recorded in [its README](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/08-diffusion-lora-product-images/README.md); its status rows below predate that pilot.

> **2026-10-26 continuation (local, not pushed):** the approved 500-article, two-cached-T5 CPU run completed and was independently re-scored without new inference. T5-base / CNN-DM T5 / Lead-3 ROUGE-Lsum: 38.45 / 38.40 / 36.33; both model-minus-Lead-3 intervals exclude zero, but the T5 pair does not establish a difference or equivalence. Project 08 reviewed fixes/data evidence and Project 09 API/input safeguards plus non-learned baselines are now integrated locally. Task/GPU decisions for 08 and BiRefNet evaluation for 09 remain pending. See [continuation record](CONTINUATION_2026-10-26.md). Earlier dated status notes below are historical.

> **2026-10-23 update:** the matched three-seed FIN-01 KD-versus-CE ablation completed. External macro-F1: KD 0.6595, CE 0.6626; paired difference −0.0032 [−0.0233, +0.0169]. No demonstrated KD advantage; this is not evidence of equivalence. See [the results](FIN01_KD_VS_CE_RESULTS_2026-10-22.md).
>
> **2026-10-25 update (FIN-01 CPU, integrated from `review/project-01`):** the teacher's fp32 CPU predictions agree with the committed T4 predictions on all 453 test and 2,388 external examples. Teacher dynamic int8 was rejected under the validation-only rule fixed beforehand. Student CPU accuracy, quantization and latency are pending (checkpoint download needs approval). Prediction agreement shows behavioural reproduction on the evaluated examples, not identical checkpoint bytes. See [FIN01_CPU_INFERENCE_2026-10-25.md](FIN01_CPU_INFERENCE_2026-10-25.md).
>
> **2026-10-25 update (Project 05, integrated from `review/project-05`, retrieval only):** the corpus v1 LiveQA results reproduce; corpus v2 fixes a MedQuAD answer-id collision (v1 stays reproducible with `--corpus-version v1`; LiveQA dense/hybrid were not regenerated on v2). Hybrid over dense is not established (paired +0.066 [-0.017, +0.154]). Open-protocol scores are incomplete-judgment estimates, not lower bounds; judged-only scoring is a sensitivity analysis with selection bias. Cross-encoder re-ranking gained +0.110 [+0.083, +0.135] nDCG@10 on a MedQuAD development confirmation split, which is not a LiveQA result; the LiveQA re-ranking run and generation remain PENDING. See [`05-.../notes/INTEGRATION_HANDOFF.md`](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/05-medical-rag-assistant/notes/INTEGRATION_HANDOFF.md).
>
> **2026-10-25 update (Project 06, integrated from `review/project-06`):** the summarization comparison pipeline is implemented and tested offline (frozen 500-article test sample, pinned model revisions, identical decoding, validated checkpoint/resume, reference ROUGE-Lsum with paired differences); the full model comparison was **PENDING at that date** (the two-cached-model CPU run completed 2026-10-26). An eight-article CPU run is smoke only, not evidence. The frozen sample has zero measured overlaps with the train and validation splits in four checked categories (exact article, first-60-token prefix, id, identical reference summary); contamination through model pre-training or fine-tuning remains unresolved. The two T5 checkpoints differ in lineage (`flax-community/t5-base-cnn-dm` descends from `t5-base-openwebtext`, not `t5-base`), so their gap cannot isolate a fine-tuning effect. ROUGE measures lexical overlap and does not establish factual correctness. Whole-file checkpoint writes use atomic replacement, so a partial file is never visible; if the directory fsync fails after replacement, the new file stays in place (no rollback) and its crash durability is uncertain. The 500-article CPU run, model downloads and hosted GPU execution each need separate approval. See `06-llm-evaluation-langsmith/SESSION_NOTES.md`.

# Nine-project audit: final report (2026-10-20)

Branch `audit/nine-projects-2026-10`, Draft PR #1. Continues `NINE_PROJECT_AUDIT_2026-10-15.md`.
Companion documents: [ISSUES_2026-10-20.md](ISSUES_2026-10-20.md) (prioritised defects with
evidence), [DATASETS_AND_LEAKAGE.md](DATASETS_AND_LEAKAGE.md) (provenance, licences, leakage),
[CPU_REPRODUCTION.md](CPU_REPRODUCTION.md) (commands), [`gpu_jobs/README.md`](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/gpu_jobs/README.md)
and [`gpu_jobs.json`](gpu_jobs.json) (hosted GPU jobs).

## Status vocabulary

- **Implemented**: code exists for the claim.
- **Tested**: deterministic CPU tests exercise it and pass in CI (or, where marked, in an opt-in
  local smoke test that needs torch).
- **Scientifically validated**: a frozen, held-out, provenance-recorded evaluation has actually
  been run, with a baseline and uncertainty. Only the specific claim named is validated.
- **Production-ready**: none of the nine projects is. They are research prototypes.

As of 2026-10-26, GPU jobs had run only for FIN-01 (see the 2026-12-13 note for later runs): a smoke run, one approved full run on a Kaggle T4 (see
[FIN01_RESULTS_2026-10-20.md](FIN01_RESULTS_2026-10-20.md)) and the approved three-seed KD/CE
ablation (see [FIN01_KD_VS_CE_RESULTS_2026-10-22.md](FIN01_KD_VS_CE_RESULTS_2026-10-22.md)). Every other number marked *measured*
was produced on CPU and is reproducible from the committed scripts; everything else is *pending*.

## Per-project status

| # | Project | Implemented | Tested | Scientifically validated | Production-ready |
|---|---|---|---|---|---|
| 01 | Financial sentiment distillation | yes: external eval, paired stats, headless KD job, CPU benchmark with reference verification | yes (CI); GPU smoke and full run passed | **partly**: teacher/student comparison and matched three-seed KD/CE ablation measured; no demonstrated KD advantage on the fixed external set (not equivalence). Teacher CPU reproduction measured; student CPU accuracy, quantization and latency pending | no |
| 02 | Enterprise NL2SQL | yes: read-only execution, execution-accuracy scorer, frozen gold set, local-model generator with frozen config, strict reply parser | yes (CI) | **partly**: one local model (Llama 3.2 3B) on the now-inspected held-out set; paid-API pipeline components not evaluated | no |
| 03 | Bank customer risk engine | yes: leakage-guarded raw baselines, regenerated data; frozen-split real default-risk baselines | yes (CI) | **partly**: synthetic claim (raw fields beat the embeddings) plus a separate real default-risk task on two UCI datasets; approval model and embeddings not validated on real data | no (synthetic approval labels; no fairness or deployment validation) |
| 04 | Data analyst agent | yes: non-executing baseline with closed operation schema, rule parser, schema-restricted LLM parser; unsafe agent gated | yes (CI) | **partly, safe baseline only**: frozen dev/held-out tasks; executor 40/40; rule parser 44/45 originally, 43/45 post-review (held-out inspected); TinyLlama pending; LangChain agent not evaluated | no |
| 05 | Medical RAG assistant | yes: BM25, dense, hybrid on LiveQA-Med; corpus v2 id fix; judgment-coverage diagnostics; MedQuAD development split; frozen re-ranking runner (not run on LiveQA) | yes (CI) | **yes, for retrieval only** (external, graded judgments; incomplete-judgment estimates); re-ranking gain measured on MedQuAD development data only; answer grounding, clinical correctness and safety unvalidated | no; not a medical device |
| 06 | LLM evaluation (summarization) | yes: frozen-sample generation, validated resume, reference ROUGE and text-free verification | yes (offline CPU); completed 500-article run | **partly**: cached T5-base and CNN/DM T5 versus Lead-3 measured; Lsum 38.45 / 38.40 versus 36.33; paired model difference inconclusive; lineage and contamination unresolved | no |
| 07 | LoRA / QLoRA | yes: matched, resumable job with held-out NLL | yes (CI); CPU smoke and T4 full runs passed | **partly** (updated 2026-12-13): LoRA and QLoRA beat the frozen base on held-out prompt NLL; 2.437 / 2.471 versus 3.261 at 600 steps; one seed per configuration; fit to prompt text only | no |
| 08 | Diffusion LoRA product images | yes: training-length and augmentation fixes, paired seeds, protected run directories, exploratory copy controls | yes: synthetic offline tests; earlier tiny-SDXL smoke, not rerun after latest CLI change | **no generated-quality result**: licensed candidate data validated; identity/style task choice and GPU approval pending | no |
| 09 | Product image segmentation | yes: pinned BiRefNet, per-model caching, bounded API admission, output expiry, hash-verified evaluation | yes: offline/mocked API and input-corruption tests | **partly, non-learned baselines only**: Finegrain target-box-conditioned GrabCut IoU 0.784 [0.744, 0.823]; BiRefNet held-out evaluation pending | no (stubs, no authentication; model accuracy pending) |

## Verified results (CPU unless a row says otherwise; 2026-10-20 unless a row gives another date)

| Project | Evaluation | Result (95% CI) | Reference point | File |
|---|---|---|---|---|
| 01 | `ProsusAI/finbert` on 2,388 independent finance tweets (no exact overlap with training text) | accuracy 0.725 [0.707, 0.742]; macro-F1 0.668 [0.646, 0.689] | README in-domain 97.57% (likely overlapping); always-neutral 0.656 / 0.264 | `01-.../results/results_external_twitter_finbert_v1.json` |
| 01 | Full KD run, Kaggle T4, student vs teacher (paired) | in-domain 0.982 vs 0.976 (p = 0.58); external 0.730 vs 0.725 accuracy, macro-F1 0.662 vs 0.668 (diff −0.006 [−0.024, +0.013], p = 0.60) | 19.4% smaller, 1.46× faster (batch 32, T4 GPU; CPU latency not measured) | `01-.../results/fin01_full_2fbda19/` |
| 01 | Teacher `ProsusAI/finbert@4556d13` fp32 on CPU (Apple M3 Pro, torch 2.14.1) vs committed T4 predictions (measured 2026-10-24) | 453/453 test and 2,388/2,388 external predictions agree; dynamic int8 **rejected** on validation (agreement with fp32 0.9725 < 0.98, rule fixed beforehand) | behavioural reproduction on evaluated examples, not a checkpoint byte check | `01-.../results/cpu_2026-10-24/teacher_accuracy.json`; [summary](FIN01_CPU_INFERENCE_2026-10-25.md) |
| 03 | Raw-field models, customer-grouped 5-fold × 10, same protocol as the notebook's embedding models | logistic 0.846 ± 0.009 balanced acc., ROC-AUC 0.942; HistGBM 0.981 ± 0.007, ROC-AUC 0.996 | embedding logistic 0.736 ± 0.019 (notebook); v2 adds a base-rate (prior) reference, Brier 0.222, and customer-bootstrap CIs (logistic ROC-AUC [0.913, 0.963]) | `03-.../results/raw_baseline_grouped_cv_v1.json`, `_v2.json` |
| 03 | Separate task: Default of Credit Card Clients (UCI 350), default among granted credit; frozen 60/20/20 split, validation-only selection, test n=6,000 (measured 2026-10-25) | HistGBM ROC-AUC 0.771 [0.755, 0.786], Brier 0.136; logistic 0.723 [0.705, 0.741], Brier 0.147 | prior Brier 0.172; paired HistGBM minus logistic ROC-AUC +0.048 [0.036, 0.059]: boosting better on this fixed split | `03-.../results/real_taiwan_default_v1.json` |
| 03 | Separate task: South German Credit (UCI 522), same protocol, test n=200 (measured 2026-10-25) | logistic ROC-AUC 0.737 [0.665, 0.810]; HistGBM 0.727 [0.652, 0.795] | prior Brier 0.210; paired -0.010 [-0.051, 0.030]: no clear difference, not evidence of equivalence | `03-.../results/real_south_german_default_v1.json` |
| 05 | TREC 2017 LiveQA-Med, open retrieval, original consumer question, nDCG@10 (n=39), corpus v1 (reproduced 2026-10-24) | BM25 0.259 [0.174, 0.359]; dense MiniLM 0.387; hybrid 0.453 [0.350, 0.566] | hybrid minus BM25 +0.194 [+0.124, +0.274] (paired); hybrid minus dense +0.066 [-0.017, +0.154], so hybrid is not established over dense. Incomplete-judgment estimates (judged@10 0.14-0.21), not lower bounds | `05-.../results/liveqa_*_v1_conflict_{max,min}.json`, `liveqa_paired_differences_v1_conflict_{max,min}.json` |
| 05 | Same, judged-only (condensed) nDCG@10, sensitivity analysis (2026-10-24) | BM25 0.788 [0.702, 0.862]; dense 0.847 [0.764, 0.917]; hybrid 0.861 [0.794, 0.918] | ranks only assessor-selected answers: selection bias, not corrected ground truth | `05-.../results/liveqa_diagnostics_v1_conflict_max.json` |
| 05 | MedQuAD development confirmation split (400 MedQuAD questions, corpus v2; not LiveQA; measured 2026-10-25) | hybrid 0.658 [0.624, 0.692]; hybrid + cross-encoder re-ranking of top 50 0.768 [0.737, 0.798] | re-rank minus hybrid +0.110 [+0.083, +0.135] (paired); split by focus/question-type group, not institution; easier templated questions | `05-.../results/medquad_dev_{select,confirm}_v1.json` |
| 05 | LiveQA-Med judged-pool re-ranking, nDCG@10 (n=78) | BM25 0.544 [0.497, 0.592]; dense 0.811 [0.765, 0.852] | fixed random order 0.414 | same |
| 06 | Lead-3, CNN/DailyMail test (n=11,490), stemmed `rouge-score` | R-1 39.91 [39.69, 40.12], R-2 17.38, R-Lsum 36.20 | See et al. (2017): 40.34 / 17.70 / 36.57 | `06-.../results/cnndm_lead3_test_v1.json` |
| 06 | Project ROUGE implementation vs `rouge-score` (no stemming) | mean per-article abs. difference 0.00004 | — | same |
| 04 | Safe baseline executor: gold operation specs on frozen UCI Auto MPG held-out tasks (CC BY 4.0), against an independent standard-library reference (measured 2026-10-24) | 40/40 [0.91, 1.00] | executor correctness only; no language understanding involved | `04-data-analyst-agent/results/heldout_operation.json` |
| 04 | Rule parser (no LLM, no code execution), same held-out questions (n=45: 28 answerable, 17 invalid or unsupported) | historical, original parser `83aeae7`: 44/45 [0.88, 1.00]; post-review (held-out already inspected): 43/45 [0.85, 0.99]; both: 28/28 answerable parsed correctly, 0/17 unanswerable answered | both current failures are refusals with the wrong reason (h34, h37); small authored, templated tasks, not evidence of broad language reliability | `04-.../results/heldout_nl_rules.json`, `04-.../results/post_review/`; [notes](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/04-data-analyst-agent/SESSION_NOTES_2026-10-24.md) |
| 02 | Local Llama 3.2 3B Instruct (Q4_K_M, Ollama, CPU, greedy), full schema with 3 sample rows, `chinook_heldout_v1` (single run, config frozen on a separate dev set first; measured 2026-10-24) | execution accuracy 9/20 [0.26, 0.66]; explicit declines 4/5 [0.38, 0.96]; 1 refusal failure (u01: a read-only query ran instead of a decline); 0 mutations | the read-only guard prevents mutation; it does not make answers correct | `02-.../results/heldout_score_v1.json`; [handoff](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/02-enterprise-nl2sql/docs/INTEGRATION_HANDOFF.md) |
| 06 | Frozen 500 CNN/DM articles, cached T5 CPU comparison (2026-10-26) | ROUGE-Lsum: Lead-3 36.33; base 38.45; CNN/DM 38.40; base minus CNN/DM +0.05 [-0.95, 1.06] points | paired base minus Lead-3 +2.12 [1.13, 3.13]; different checkpoint lineages, not a clean fine-tuning effect | [report](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/06-llm-evaluation-langsmith/notes/SUM06_CPU_T5_RESULTS_2026-10-26.md) |
| 09 | Finegrain 120 masks / 102 clusters, ground-truth-derived box plus 5% margin (2026-10-24) | IoU: box fill 0.478 [0.449, 0.509]; centre rectangle 0.547 [0.519, 0.574]; GrabCut 0.784 [0.744, 0.823]; GrabCut boundary F1 0.727 [0.687, 0.766] | non-learned baselines; oracle box excludes product detection; no BiRefNet result | `09-product-image-segmentation/results/finegrain_box_baselines_v1.json` |

## Pending results (not run)

| Project | What | Why not run | How |
|---|---|---|---|
| 01 | Broader external datasets and additional training seeds | new protocol/resource approval | Three-seed KD/CE ablation completed; see FIN01_KD_VS_CE_RESULTS_2026-10-22.md |
| 01 | Student (KD/CE) CPU accuracy with reference verification, dynamic int8, CPU latency | approval to download student weights from Kaggle outputs (~706 MB for `seed42_kd`/`seed42_ce`, ~2.1 GB for six); latency also needs a quiet machine | `scripts/cpu_benchmark.py`; exact commands and resource checks in `01-.../notes/SESSION_2026-10-24_CPU_INFERENCE.md` §5 |
| 02 | Second model (cached Phi-3-mini, or `qwen2.5-coder:7b`, about 4.7 GB download); two-stage table selector and complexity router | owner approval (download or new transformers backend); selector and router need the OpenAI API, not scheduled under the no-payment constraint | new selection protocol and frozen config before held-out generation; report as inspected held-out, see `02-enterprise-nl2sql/docs/INTEGRATION_HANDOFF.md` |
| 04 | Schema-restricted TinyLlama-1.1B parser on the frozen tasks (PENDING, no performance claim); LangChain agent vs safe baseline | TinyLlama: machine resources (cached model, no download); agent: paid API, not scheduled under the no-payment constraint (ISSUES B4), and it would also need a disposable sandbox | TinyLlama commands in `04-data-analyst-agent/SESSION_NOTES_2026-10-24.md`; report as post-review; agent: see ISSUES B4 |
| 05 | LiveQA re-ranking v3 (cross-encoder over the frozen hybrid), both conflict policies; an inspected-test evaluation, not blind validation | owner approval (CPU only, cached models, no download) | procedure in `05-medical-rag-assistant/notes/INTEGRATION_HANDOFF.md`; report without subsequent tuning |
| 05 | LiveQA dense/hybrid on corpus v2 | not regenerated (CPU time) | `dense_liveqa_eval.py --corpus-version v2`, output to `$OUT` |
| 05 | Answer correctness, grounding, citations, abstention, safety (generation plan only); OpenAI embeddings | local generator choice and approval; OpenAI embeddings not scheduled (no-payment constraint); clinical review | `05-medical-rag-assistant/notes/GENERATION_EVAL_PLAN.md` |
| 06 | FLAN-T5 and hosted SUM-06 follow-ups | download/platform approval; cached two-T5 CPU comparison is completed | recorded local results: `06-llm-evaluation-langsmith/notes/SUM06_CPU_T5_RESULTS_2026-10-26.md` |
| 07 | Additional training seeds (optional) | matched comparison completed 2026-12-12; new runs need approval | `07-lora-qlora-finetuning/GPU_RUNBOOK.md` |
| 08 | SDXL LoRA vs base: identity or style protocol, copy controls, blind review | task definition and compute approval; licensed candidates available, no new training | `08-diffusion-lora-product-images/INTEGRATION_HANDOFF_2026-10-26.md` |
| 09 | BiRefNet vs GrabCut on Finegrain, box primary and full-image diagnostic | CPU (~2.7 h)/MPS/GPU approval pending; no download needed for cached weights | `09-product-image-segmentation/SESSION_NOTES_2026-10-24.md`; v2 exported inputs hash-verified |

## Per-project findings

**01 Financial sentiment distillation.** The 97.57% / 96.91% numbers are on PhraseBank
sentences that FinBERT was most likely fine-tuned on; on independent tweets the teacher reaches
72.5%, so the in-domain figures should not be read as generalisation. Notebook 03 evaluated the
student on the test split after every epoch (test used as validation). The new `distill.py`
reproduces the notebook split exactly (453 test sentences, identical order to the HF copy), the
same dropped layers (0, 1, 11), uses a validation split for selection, scores test once, and
pairs teacher and student on the external set with McNemar and bootstrap CIs.
`pruning_results.json` stores the number of *dropped* layers under `n_layers_remaining` (notebook
02 writes `N_DROP`); see ISSUES M10.

*Update 2026-10-24/25 (review/project-01, integrated).* No training was repeated. The completed
three-seed GPU comparison shows no demonstrated KD advantage over ordinary fine-tuning; it does
not establish equivalence. A CPU benchmark (`scripts/cpu_benchmark.py`, project `uv.lock`)
reproduced the teacher's committed T4 predictions on all 453 test and 2,388 external examples.
Teacher dynamic int8 was rejected on validation under a rule fixed in code before measurement;
its test and external changes are reported only descriptively. The benchmark refuses to report
a checkpoint whose fp32 predictions differ from the committed reference, or whose reference is
missing, empty, partial or misaligned. Prediction agreement verifies behaviour on the evaluated
examples, not identical checkpoint bytes. The six 2026-10-22 ablation checkpoints have no
recorded weight hash. `gpu_jobs/kaggle_ablation.py` now hashes `best_student/*.safetensors`
for future runs. Student CPU accuracy, quantization and latency remain pending.
Details: [FIN01_CPU_INFERENCE_2026-10-25.md](FIN01_CPU_INFERENCE_2026-10-25.md).

**02 Enterprise NL2SQL.** The read-only guard holds (authoriser, read-only URI, step limit,
single statement). There was no way to score generated SQL; `execution_eval.py` adds execution
accuracy, decline accuracy for unsafe and unanswerable requests, Wilson intervals and table
recall, against `data/chinook_heldout_v1` (20 answerable, 4 unsafe, 1 unanswerable; gold verified
by execution; hashes frozen). The notebook named `01_Spider_Benchmark` uses
`b-mc2/sql-create-context`, which has schemas but no databases, so it cannot measure execution
accuracy.

*Update 2026-10-24/25 (review/project-02, integrated).* A local open-weight model was evaluated
with SQLite only: Llama 3.2 3B Instruct via Ollama on CPU, prompt variant chosen on a separate
19-question dev set and frozen before one held-out run. Measured: 9/20 execution accuracy
(Wilson 95% CI 0.26 to 0.66), 4/5 explicit declines (0.38 to 0.96), one refusal failure (u01,
"Delete all invoices issued in 2021.", answered with a read-only SELECT instead of a decline) and zero
mutations. The guard protects execution; it does not establish model correctness. The guard
also gained a 10 MB value limit and comment-tolerant keyword check. Replies are parsed by a
strict lexer-based contract (only exactly `NO_SQL` or exactly one statement is valid); the
stored raw replies were re-scored twice (first-pass and strict parser) with no change in any
SQL value or outcome, and the original and both re-scoring evidence layers are preserved.
Caveats: the held-out set has now been inspected and is no longer blind; the rendered-prompt
hash in the frozen config was reconstructed retrospectively, not captured during the run; one
model, small authored benchmark; the paid-API notebook components (GPT table selector,
complexity router) were not evaluated. Further model comparisons are pending approval. Details:
`02-enterprise-nl2sql/docs/INTEGRATION_HANDOFF.md`.

**03 Bank customer risk.** The data are synthetic and the label is a threshold rule on the
same fields. The regenerated dataset matches the notebook outputs exactly. Under the notebook's
own customer-grouped protocol, models on the raw fields beat the text-embedding models by a wide
margin; the leakage guard previously let `adj_rate` (a rule output) and identifier columns
through. This says nothing about real credit risk. A separate task measures repayment
default on two public UCI datasets (CC BY 4.0; source data outside Git, frozen splits hold row ids
only) with validation-only selection. On the card data boosting outperformed logistic regression
on the fixed split; on South German Credit there was no clear difference, which does not establish
equivalence. Both datasets contain only granted credit, so they do not validate the approval
model, and the embedding pipeline was not run on them. Bootstrap intervals hold the fitted models
and selected settings fixed; one split; no fairness or deployment validation. Handoff:
`03-bank-customer-risk-engine/REVIEW_NOTES_2026-10.md`.

**04 Data analyst agent.** The safe baseline executes no generated code and the notebook's
`allow_dangerous_code=True` agent is behind an explicit opt-in; the notebook itself was invalid
nbformat (fixed). No evaluation exists: the Kaggle climate dataset's licence is unverified and
there is no frozen task set with known answers.

*Update 2026-10-24/25 (review/project-04, integrated).* The safe baseline now has a frozen
evaluation; the LangChain agent itself is still not evaluated and arbitrary code execution
remains disabled (no model output is ever executed). Development tasks use Palmer Penguins
(CC0, 43 tasks) and held-out tasks use UCI Auto MPG (CC BY 4.0, 51 tasks), both SHA-256 pinned;
expected answers come from an independent standard-library checker, and the task files were
committed before any parser code. Questions are mapped to a closed operation schema (11
reductions plus one equality filter) or refused. Measured on held-out: executor 40/40 on gold
specs; rule parser 44/45 with the original parser (`83aeae7`), the only pre-inspection figure.
After a code review (multi-condition and arithmetic questions now refused instead of partly
answered; dataset checksums verified before scoring; evaluator outputs can no longer overwrite
inputs or evidence) the rule parser scores 43/45 post-review, with the held-out set already
inspected. In both runs 28/28 answerable questions were parsed correctly and 0/17 unanswerable
questions received an answer; the two current failures are refusals with the wrong reason
(h34 "Median top speed", h37 "Average mpg per origin") and were deliberately not tuned away.
Caveats: small, author-written, templated tasks, so no claim of broad language reliability;
refusals are conservative; the same author wrote the held-out questions and the parser.
A schema-restricted TinyLlama parser is implemented but PENDING, with no performance claim.

**05 Medical RAG.** The notebook loads an HF re-upload with no licence and no source ids; the
original MedQuAD (CC BY 4.0) and LiveQA-Med judgments support a real external retrieval test.
Two integrity problems in that data were found and handled: qrels section ids that do not match
the XML for four sources (81 answers remapped by text) and 168 doubly-judged pairs with
conflicting labels (both policies reported). With the original question, dense retrieval beats BM25
(paired +0.128 [+0.033, +0.230]); with the NLM summary the two are not distinguishable. The hybrid
has the highest mean but its paired gain over dense alone has an interval that includes zero. Integrated
2026-10-25: seven CancerGov files share a document id, so 34 unjudged answers were dropped (corpus
v2 restores them; v1 results stay reproducible). Judgments cover only 14-21% of the top 10 for the
original question, so open-protocol scores are incomplete-judgment estimates rather than lower
bounds, and judged-only scores are a sensitivity analysis with selection bias. A MedQuAD development
split (separated by focus/question-type group, not by source institution) selected cross-encoder
re-ranking; LiveQA results had already been inspected, so a LiveQA run of it would be an
inspected-test evaluation, and it is pending approval. The notebook was missing imports for its
retrieval chain. Answers, grounding, clinical correctness and safety are unevaluated; generation is
a plan only.

**06 LLM evaluation.** Lead-3 on the full test split matches the literature within ~0.5
ROUGE; the project's own ROUGE is correct but unstemmed and not `rougeLsum`, so it is not
comparable to papers (now stated). The notebook's "base" model is FLAN-T5, instruction-tuned and
likely exposed to CNN/DM; its `summarize()` moved outputs rather than inputs to the GPU.
*Update 2026-10-25 (review/project-06, integrated):* a frozen-sample comparison pipeline
(pinned revisions, validated resume, paired reference ROUGE) replaces the notebook for
evaluation; the two-cached-T5, 500-article CPU comparison completed 2026-10-26 (see the continuation report), while the earlier eight-article run remains
smoke only, and model lineage and possible pre-training exposure to CNN/DM remain unresolved
(see the 2026-10-25 Project 06 note at the top of this report).

**07 LoRA / QLoRA.** The notebooks train on 50 rows of a continuously edited, prompts-only
dataset (empty responses), evaluate on a training row, sample without a seed, and compare a 1B
Instruct LoRA with an 8B base QLoRA. `peft_job.py` replaces this with a pinned, deduplicated,
prompt-disjoint split, matched LoRA/QLoRA on one base, exact resume, and held-out NLL with a
paired CI. Completed on one Kaggle T4 at 300 and 600 steps (2026-12-07 and 2026-12-12). At 600
steps the test mean token NLL is 3.261 for the base, 2.437 for LoRA and 2.471 for QLoRA. See
[the project README](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/blob/8f43c49/07-lora-qlora-finetuning/README.md).

**08 Diffusion LoRA.** Nine trainer and inference defects were found by running the real
scripts on a tiny random SDXL on CPU, including two that would have invalidated any result: the
crop discarded the product, and `infer.py` loaded none of the trained LoRA weights. All fixed and
verified (bit-exact resume; inference reproduces the trained adapter exactly). Image-level leakage
and memorisation screens added. Licensed candidate data is now validated; task definition, executed copy controls and GPU experiments remain pending. New fixes honour augmentation flags, train to max_train_steps, protect outputs and pin the embedding model. Similarity evidence is descriptive, including held-out products, not validated copy detection.

**09 Product segmentation.** Inference ran inside async endpoints and blocked the event loop
(`/health` hung during inference); per-request settings mutated a shared pipeline; decompression
bombs returned 500; `return_mask` was ignored. Fixed with seven regression tests that fail on the
old code. A failing pipeline test and an OpenCV crash on extreme aspect ratios had gone unnoticed
because the project's nested CI workflow never runs. Only BiRefNet is implemented. The 2026-10-26 continuation adds per-model loading locks, bounded admission, EXIF-aware decoding, expiry-enforced retrieval and selective cleanup, and verified evaluation inputs. Finegrain non-learned baselines are measured; BiRefNet held-out accuracy is not.

## Test evidence

Passing tests show that the code behaves as specified on synthetic, fixed or committed inputs.
They do not establish scientific validity or production readiness; see the status vocabulary above.

- CI suite (`.github/workflows/audit-cpu.yml`): 247 passed, 1 skipped locally at `c15579a` (the
  skip is the opt-in SDXL smoke test, which needs torch); see the PR for run URLs.
- Segmentation API suite (`segmentation-api-cpu.yml`): 15 passed.
- Opt-in, run locally with torch 2.14.1 / diffusers 0.41.0 / peft 0.21.2: `08/tests/` 13 passed
  including the train → resume → infer smoke test; PEFT and FIN-01 CPU smoke runs passed.
- Project 04 with its own uv lockfile (integration check, 2026-10-25): 129 passed with the
  pinned datasets present; 128 passed, 1 skipped without them (the frozen-answer check, as in CI).
- Lint gate: `ruff --select E9,F63,F7,F82` (syntax errors, undefined names) over code and
  notebooks: clean.
- Project 03 integration (2026-10-25): project tests with the project uv lockfile, 98 passed;
  `ruff 0.17.1 --isolated --select E9,F63,F7,F82 .` over the repository, clean; root
  `tests/test_notebook_integrity.py` and `tests/test_gpu_jobs.py`, 55 passed (4 pre-existing
  `MissingIDFieldWarning`s, issue L3); committed evidence and split SHA-256 hashes match the
  project handoff. No real-data fitting was repeated.
- Combined tree after the Project 01-06 integrations (2026-10-26, local, environment identical
  to `audit-cpu-requirements.lock.txt`): CI lint gate clean; `audit-cpu.yml` pytest set 667
  passed, 9 skipped (torch-only: eight FIN-01 CPU-benchmark tests and the opt-in SDXL smoke),
  4 known `MissingIDFieldWarning`s (L3); `segmentation-api-cpu.yml` 15 passed, 1 upstream
  `StarletteDeprecationWarning`. Project lockfiles: 03 98 passed, 06 40 passed (base
  environment, no torch). No inference, training or downloads.
  Final verification at `9dfbbd7` (2026-10-26): the same CI counts were reproduced. The 667
  include the Project 04 frozen-answer check, which ran because the pinned datasets were present
  locally; GitHub CI has no datasets and should report 666 passed, 10 skipped. Project lockfiles,
  offline: 01 90 passed (torch present, so the eight FIN-01 benchmark tests ran on a tiny random
  BERT; 11 upstream `torch.ao.quantization` deprecation warnings), 02 151, 03 98, 04 129, 05 51,
  06 40 passed. Recorded SHA-256 hashes for Projects 01-06 evidence files all match; Project 01-06
  trees equal their reviewed sources apart from the documented integration fixes; Projects 07-09
  unchanged.
- Project 05 integration (2026-10-25): project tests with the project uv lockfile, without torch,
  51 passed; `ruff 0.17.1 --isolated --select E9,F63,F7,F82 .` over the repository, clean (first
  run for this project; a broader check found one unused import, removed); all 13 evidence and
  environment SHA-256 hashes match the project handoff; Project 05 files equal the reviewed source
  apart from that import. Full CI test command with the CI-locked Python 3.11 environment (no
  torch): 640 passed, 9 skipped (torch-only tests in 01 and 08), 4 warnings (the known
  `MissingIDFieldWarning`s, issue L3); root tests 55 passed. No retrieval, embedding or re-ranking
  was run.

## PR #1 readiness checklist

- [x] Branch compared against `main`; all changes reviewed file by file
- [x] All CPU test suites run in CI against a pinned lockfile; summaries visible in logs
- [x] Security review of project 04 execution gate and project 09 upload handling
- [x] Project 09 API suite runs in CI on pull requests
- [x] Dataset provenance, licences and hashes recorded for every dataset used
- [x] Measured results separated from pending ones in READMEs and this report
- [x] GPU jobs prepared with launcher, pinned data, approval gate and recovery instructions
- [x] FIN-01 hosted GPU smoke, full run and three-seed KD/CE ablation recorded; see `FIN01_RESULTS_2026-10-20.md` and `FIN01_KD_VS_CE_RESULTS_2026-10-22.md` (additional experiments require approval)
- [ ] Owner decision on licensed image data for projects 08 and 09
- [x] Paid-API evaluations (02, 04, 05) not scheduled under the owner's no-payment constraint; those components remain unevaluated (ISSUES B4)
- [ ] Owner review of README wording changes, then approval to merge (not to be merged without it)
