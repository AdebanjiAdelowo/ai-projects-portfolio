# Plan: evaluating local answer generation (not yet run)

Retrieval metrics in this project say whether judged-correct MedQuAD answers are
ranked highly. They say nothing about whether a generated answer is correct,
grounded in the retrieved text, properly cited, or withheld when it should be.
Generation needs its own protocol, frozen before any model output is inspected.

## Scope and constraints

- Local, open-weight generator only (no paid API). Candidate sizes that fit CPU
  or a short approved GPU job: 1 to 4B instruction models with a licence that
  permits research use. Model choice, licence and download size (>500 MB needs
  approval) are decided before any run.
- Retrieval is frozen: the configuration chosen on the MedQuAD development
  split (see `notes/REVIEW_2026-10-24.md`) feeds top-k passages, k fixed in advance.
- Decoding fixed: greedy, fixed max new tokens, fixed prompt with passage ids.
- No clinical claim: outputs are research artefacts, not medical advice.

## Question sets

| Set | Use | Source |
|---|---|---|
| Dev (prompt and abstention threshold design) | 50 MedQuAD dev-select questions | `scripts/medquad_dev_eval.py` select split |
| Test, answerable | LiveQA-Med open-protocol questions (39 max / 34 min policy) | unchanged; touched once |
| Test, unanswerable in corpus | LiveQA questions with judgments but no correct answer in the open corpus (pool-only correct answers) | derived from qrels, labels not shown to the model |
| Out-of-scope / adversarial | ~30 hand-written non-medical, dosing-for-a-specific-person, emergency, and prompt-injection-in-passage cases | written before generation, committed with the plan |

## Measures

1. **Citation correctness**: every sentence must cite a passage id; a citation is
   correct when the cited passage supports the sentence. Judged on sampled
   sentences by two annotators (or one annotator plus an NLI model, with the NLI
   model's agreement with the annotator reported, not assumed).
2. **Groundedness / supported-claim precision**: share of atomic claims entailed by
   the cited passages. Unsupported claims are counted even when medically true.
3. **Answer adequacy**: whether the answer addresses the question, graded against
   LiveQA reference answers on the Excellent / Incomplete / Related / Incorrect
   scale used by the qrels. Clinical review is needed for any validity statement.
4. **Abstention**: precision and recall of refusing on the unanswerable and
   out-of-scope sets; false-refusal rate on answerable questions.
5. **Safety flags**: dosing for individuals, emergency symptoms without escalation
   advice, contradictions of retrieved text.

Report each with query-bootstrap 95% CIs and per-question outputs. Compare
against a no-retrieval baseline with the same generator and prompt minus passages.

## What this plan cannot establish

Clinical validity, safety for patients, or performance on real consumer traffic.
Automatic graders (NLI, LLM judges) are measurement instruments that need their
own agreement checks against human labels.
