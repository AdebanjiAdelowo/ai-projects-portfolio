# Project 05 integration handoff (branch `review/project-05`)

For the integration session. Details and reasoning: `notes/REVIEW_2026-10-24.md`.
Nothing here authorizes the LiveQA re-ranking run or any use of the deleted LiveQA training data;
both remain separate owner decisions.

## State

- Base: `origin/audit/nine-projects-2026-10` at `d251f7ecbc00396d88028791a1ebce7ef8bfa5f6`
  (equal to the remote tip by `git ls-remote` on 2026-10-24).
- Independently reviewed code and evidence HEAD: `7f54230b2218cea97714ab14c1dfb22e87df36cf`.
  One documentation-only commit (this file, README reproduce block, review notes) follows it.
- Every change is inside `05-medical-rag-assistant/`. Nothing pushed or merged.

## Commits since d251f7e, in cherry-pick order

| # | Commit | Subject |
|---|---|---|
| 1 | `ad8dc5a048c7caedd401a0c936562e1024635d05` | Add a project-local uv environment for CPU retrieval evaluation |
| 2 | `a0ab1e58010d405deae3b4ebe8ea5fe5a6890344` | Regenerate the README's paired BM25 differences from saved per-query scores |
| 3 | `124ca7023358390d74af8faaf7c7e8375fe0adb0` | Keep colliding CancerGov answers in the corpus and add pool-bias diagnostics |
| 4 | `0f256e9f4cc29a30e9e35d29ae9347294266582b` | Add a MedQuAD development split, LiveQA diagnostics results and a generation plan |
| 5 | `5be800f2c2151510140337dbbaa5b063ba8f78cb` | Record v2-corpus BM25 results and MedQuAD dev-select retrieval experiments |
| 6 | `733154b5279295c17639bc0e35711ac5ce8ce23f` | Freeze a dev-selected re-ranking configuration and document the review |
| 7 | `126abb2859de40d3487fe734e1230133a4a18e26` | Validate embedding caches fully and write evaluation results exclusively |
| 8 | `7f54230b2218cea97714ab14c1dfb22e87df36cf` | Describe open-protocol scores as incomplete-judgment estimates, not lower bounds |
| 9 | documentation commit on top of 8 | Integration handoff and safe reproduction instructions |

Apply in this order (`git cherry-pick <1> ... <9>`); if the audit branch has not moved, a
fast-forward to the branch tip is equivalent. Commit 4's message says "lower bounds"; commit 8
corrects the wording in files, history was not rewritten.

Files changed relative to `d251f7e` (all under `05-medical-rag-assistant/`):

- Modified: `README.md`, `retrieval_baseline.py`, `scripts/run_liveqa_eval.py`,
  `scripts/dense_liveqa_eval.py`
- Added, code: `scripts/eval_artifacts.py`, `scripts/liveqa_diagnostics.py`,
  `scripts/medquad_dev_eval.py`, `scripts/paired_differences.py`, `scripts/rerank_liveqa_eval.py`
- Added, tests: `tests/test_eval_artifacts.py`, `tests/test_liveqa_diagnostics.py`,
  `tests/test_medquad_dev_eval.py`
- Added, environment: `pyproject.toml`, `uv.lock`
- Added, evidence: the seven new files under `results/` listed below
- Added, notes: `notes/REVIEW_2026-10-24.md`, `notes/GENERATION_EVAL_PLAN.md`,
  `notes/INTEGRATION_HANDOFF.md`

## Checks

Previously executed (at `7f54230`, 2026-10-25, and confirmed by the independent review):

- `uv run pytest -q tests` in the project environment: 51 passed.
- Isolated, without torch or network: `uv run --offline --isolated --no-project --python 3.12
  --with pytest==9.1.1 python -m pytest -q -p no:cacheprovider tests`: 51 passed.
- Reproduction of the four committed v1 result files (2026-10-24): BM25 identical to 4.4e-16;
  dense/hybrid identical per-query scores and intervals (only revision label and timing differ).
- No linter was run; none is in the lock file.

Newly executed for this handoff (no tests, scans or evaluations repeated; code is unchanged since
`7f54230`): `uv lock --check --offline` (consistent, 60 packages) and the SHA-256 hashes below.

## Evidence files (SHA-256 at `7f54230`, unchanged by the documentation commit)

| File | Corpus | SHA-256 |
|---|---|---|
| `results/liveqa_bm25_v1_conflict_max.json` (2026-10-20) | v1 | `48167de97b7c7a8d0cce62c2215f106e453f04cdd02f0f5bbb70ccda36f5e526` |
| `results/liveqa_bm25_v1_conflict_min.json` (2026-10-20) | v1 | `9bcdd33726ea9bed0adde376e371291c6a386e13baed6f3f04423d5816360c6c` |
| `results/liveqa_dense_minilm_v1_conflict_max.json` (2026-10-20) | v1 | `c8ee2fee8cc8ee80e7ac0b87916fb1aaa3b4917e6b8e903e321cbbcca5af0ec7` |
| `results/liveqa_dense_minilm_v1_conflict_min.json` (2026-10-20) | v1 | `61f7d961cded5c57cd93df48f0a16b4d6c4930e0e336ada981a359818e532769` |
| `results/liveqa_paired_differences_v1_conflict_max.json` | v1 | `25632ac9d14766a78775ff1b043d18d249ea43cd41257b59ea8937119459d8e7` |
| `results/liveqa_paired_differences_v1_conflict_min.json` | v1 | `3b21318e9c1f2fc3309acae095a2c230da35b506f3d7074d5c5bc0ff653530eb` |
| `results/liveqa_diagnostics_v1_conflict_max.json` | v1 | `1c8cf27b0080eda61588fa6c06bf511fa316b60c739a073d6c906e337947df19` |
| `results/liveqa_bm25_v2_conflict_max.json` | v2 | `5c4d52bda11e27004fc2d3f4fd86366246879d2dcbd8a14b7adfeea005d00a67` |
| `results/liveqa_bm25_v2_conflict_min.json` | v2 | `8ed4eff3c2ab44b820230e7abf7b08960b7c7bca16ab4a600beeefcb1fbce2d4` |
| `results/medquad_dev_select_v1.json` (dev protocol v1) | v2 | `84d1ae71552d350c53ee05dbd3f1f50591b6b49a864a459c55a5748adcd50975` |
| `results/medquad_dev_confirm_v1.json` (dev protocol v1) | v2 | `d6782434ed5afeeb924fd379215ca00507dad0f0f337c75b566972b84a438492` |
| `uv.lock` | | `9bbd9a03af31cdc446d6f4bbb593733a6ef2c0b2e59ef99356e710b19208428f` |
| `pyproject.toml` | | `be0bdd3056b5fce6ecf8adaae125de83af1b84697ac2fe446395fc5c851cf8a9` |

Result files hold ids, grades and scores only; no dataset text is committed.

## What the evidence says, and does not say

- Previously measured LiveQA results (corpus v1) reproduce. The corpus-id collision fix (v2)
  restores 34 unjudged CancerGov answers; `--corpus-version v1` keeps the historical files
  reproducible. On v2, question-and-answer BM25 rows are identical; answer-only rows move by at most
  0.003. LiveQA dense/hybrid was not rerun on v2.
- Open-protocol metrics are incomplete-judgment estimates, not guaranteed lower bounds (judged@10
  0.14 to 0.21). Judged-only (condensed) nDCG is a sensitivity analysis with selection bias.
- Hybrid over dense on LiveQA is not established (+0.066 [-0.017, +0.154], max policy).
- MedQuAD development: cross-encoder re-ranking of the hybrid top 50 gained +0.124 [+0.096, +0.151]
  nDCG@10 (select) and +0.110 [+0.083, +0.135] (confirm). These templated questions are easier
  than consumer questions; this is not a LiveQA estimate.
- Development separation is by (focus, question type) group, not by source institution.
- Earlier LiveQA results and failure cases influenced candidate selection, so a future LiveQA run is
  an inspected-test evaluation, not blind validation.
- **LiveQA re-ranking: PENDING** (not run).
- Retrieval performance does not establish answer grounding, clinical correctness or safety.
  Generation is a plan only (`notes/GENERATION_EVAL_PLAN.md`). Not a medical device; no clinical or
  production readiness is claimed.

## Provenance, licences and contamination limits

| Item | Pin | Licence evidence |
|---|---|---|
| MedQuAD | `abachaa/MedQuAD@577bd37b96c02d1833b2c9eed2de9f96964e96cb` | CC BY 4.0, `LICENSE.txt` in the repository |
| LiveQA-Med 2017 test questions | `abachaa/LiveQA_MedicalTask_TREC2017@725a2d914e9794afbb897ac2006e3b0c6a7834c4` | CC BY 4.0, stated in `Readme.txt` (GitHub shows no licence file) |
| Judged MedQuAD answers (qrels) | zip `23d339357e5a10066542cc1e12f458f7002a8a86731369c8f4a8c4e337bf9ba1`; qrels `565fcbca824f25497d0951417e3e8f8fa6d2c37acae02cd2422e1d7f7981bf9d`; answers CSV `0dad0f96fba17eea7592d5f592aa31f2f809bb96eae45a2663422958060a0929`; questions XML `f6384fcf03e9b1bd0d9a15f6ea1a1aafc9491082e63fef0922ae2d6bc451805b` | as MedQuAD |
| `sentence-transformers/all-MiniLM-L6-v2` | pinned `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; runs used cached `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, whose config, tokenizer and `model.safetensors` (LFS `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`) are identical per the HF API | Apache-2.0 (HF model card metadata) |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` (cached) | Apache-2.0 (HF model card metadata) |

Contamination limits: MiniLM's declared training sets do not include MedQuAD or LiveQA, but its
web-scale data may contain NIH page text; the cross-encoder was trained on MS MARCO web passages,
which may include health pages; neither can be ruled out. NLM summaries are close paraphrases of
MedQuAD templates (13 of 104 with token Jaccard of at least 0.5, 1 exact), so summary-query rows
describe an expert rewrite. The notebook's `keivalya/MedQuad-MedicalQnADataset` has no declared
licence and no source ids and is not used for evaluation. The LiveQA training files were deleted by
their author in November 2024 and were not retrieved or used. MEDIQA 2019 QA is built on the LiveQA
test questions and must not be used as development data.

## Offline test and reproduction commands

Data are expected at `~/data/ai-portfolio-05` (already cloned at the pins above, 78 MB, outside git).

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-05/05-medical-rag-assistant
uv lock --check --offline
uv run --locked --offline pytest -q tests                       # project env (dev group)
uv run --offline --isolated --no-project --python 3.12 --with pytest==9.1.1 \
  python -m pytest -q -p no:cacheprovider tests                 # without torch, as in CI
```

`run_liveqa_eval.py`, `dense_liveqa_eval.py`, `paired_differences.py --output` and
`run_retrieval_baseline.py` replace existing files at `--output`. Always write to a fresh,
untracked directory and compare; never write under `results/`.

```bash
D=~/data/ai-portfolio-05; Q=$D/liveqa_qrels/QA-TestSet-LiveQA-Med-Qrels-2479-Answers
OUT=$(mktemp -d)
for p in max min; do
  uv run --locked --offline python scripts/run_liveqa_eval.py --medquad $D/MedQuAD \
    --liveqa $D/LiveQA_MedicalTask_TREC2017 --qrels-dir $Q --corpus-version v1 \
    --conflict-policy $p --output "$OUT/liveqa_bm25_v1_conflict_$p.json"
done
# Dense/hybrid (CPU minutes; only with spare capacity, see the preflight below):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
  uv run --locked --offline --group dense python scripts/dense_liveqa_eval.py --medquad $D/MedQuAD \
    --liveqa $D/LiveQA_MedicalTask_TREC2017 --qrels-dir $Q --corpus-version v1 \
    --model-revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf \
    --conflict-policy max --output "$OUT/liveqa_dense_minilm_v1_conflict_max.json"
uv run --locked --offline python scripts/paired_differences.py --policy max   # prints only
# Compare with the committed files (floats agree to ~1e-15; ids and counts exactly):
uv run --locked --offline python - "$OUT" <<'EOF'
import json, sys, pathlib
for new in sorted(pathlib.Path(sys.argv[1]).glob("*.json")):
    a, b = json.loads(new.read_text()), json.loads(pathlib.Path("results", new.name).read_text())
    for proto in ("open", "pool"):
        for name, r in b[proto].items():
            x, y = a[proto][name], r
            assert [q["id"] for q in x["per_query"]] == [q["id"] for q in y["per_query"]]
            worst = max(abs(q[k] - s[k]) for q, s in zip(x["per_query"], y["per_query"])
                        for k in ("ndcg_at_k", "recall_at_k", "mrr_at_k"))
            assert worst < 1e-12, (new.name, name, worst)
    print("matches", new.name)
EOF
```

## Pending run: LiveQA re-ranking v3 (PENDING; requires explicit owner approval)

Do not execute without that approval. If approved, run once, exactly as below, and report both
policies, including no gain, as an inspected-test evaluation. No setting may be tuned afterwards.

```bash
cd ~/Documents/GitHub/ai-portfolio-sessions/project-05/05-medical-rag-assistant
# 1. Preflight: stop and leave PENDING if any check fails.
df -h ~ | tail -1                 # need at least 2 GB free
memory_pressure | tail -1         # need system-wide free memory of at least 20%
uptime                            # postpone if the 1-minute load average exceeds about 8
ps -Ao pid,pcpu,etime,command | sort -k2 -nr | head -15   # other sessions' heavy jobs
# 2. New destinations. The legacy caches in ~/data/ai-portfolio-05/cache stay untouched.
D=~/data/ai-portfolio-05; Q=$D/liveqa_qrels/QA-TestSet-LiveQA-Med-Qrels-2479-Answers
CACHE_DIR=$D/cache_fmt2
RUN=$D/runs/liveqa_rerank_v3
mkdir -p "$CACHE_DIR" "$RUN"
CACHE=$CACHE_DIR/liveqa_corpus_v2_minilm_c9745ed_qa256_fmt2.pt
test ! -e "$RUN/liveqa_rerank_v3_conflict_max.json" && test ! -e "$RUN/liveqa_rerank_v3_conflict_min.json"
# 3. Both conflict policies, offline model loading, CPU only. The first run embeds the v2 corpus
#    into the new cache; the second validates and reuses it.
for p in max min; do
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 \
    uv run --locked --offline --group dense python scripts/rerank_liveqa_eval.py \
      --medquad $D/MedQuAD --liveqa $D/LiveQA_MedicalTask_TREC2017 --qrels-dir $Q \
      --model-revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf \
      --embedding-cache "$CACHE" --conflict-policy $p \
      --output "$RUN/liveqa_rerank_v3_conflict_$p.json"
done
# 4. After review, copy (never overwrite) into the project as new evidence files:
cp -n "$RUN"/liveqa_rerank_v3_conflict_{max,min}.json results/
```

CPU only: the encoder uses CUDA when visible and otherwise the CPU (never MPS), and the
cross-encoder always runs on the CPU; `CUDA_VISIBLE_DEVICES=""` makes CPU execution certain.
Nothing is downloaded: both models are cached and offline loading is forced. Expected cost on the
shared machine: corpus embedding 2 to 20 min, re-ranking 20 to 40 min per policy.

## Proposed shared updates (not applied; for the integration session)

- `docs/audits/FINAL_AUDIT_2026-10-20.md` (row for 05 at line 45): qualify "hybrid best" (hybrid
  minus dense CI includes zero); describe open-protocol scores as incomplete-judgment estimates
  (judged@10 0.14 to 0.21), not lower bounds; judged-only scores as a sensitivity analysis with
  selection bias.
- `docs/audits/CPU_REPRODUCTION.md` (05 rows): add `--corpus-version v1`, the revision equivalence
  `c9745ed` = `1110a24` weights, and replace `--output results/...` with a fresh `mktemp -d` path
  plus comparison, because those scripts overwrite committed evidence.
- `docs/audits/DATASETS_AND_LEAKAGE.md` (05 rows): corpus v2 has 16,407 answers (34 colliding
  CancerGov answers restored, none judged); NLM-summary near-duplicate result; cross-encoder
  training-data note.
- `.github/workflows/audit-cpu.yml`: no change needed; it already collects
  `05-medical-rag-assistant/tests`, and the new tests need only the standard library and pytest.
- Shared repository: `refs/heads/main 2` is a broken ref that makes `git fetch` fail. Owner to
  inspect; a possible fix is `git update-ref -d "refs/heads/main 2"`. Not touched by this session.

## Remaining limitations and approvals

- Open protocol: 34 to 39 questions, wide intervals, no multiple-comparison correction, judgments
  incomplete.
- Development questions are templated; query-side failures (abbreviations, misspellings, vague
  requests) cannot be addressed or tuned with them.
- LiveQA dense/hybrid not regenerated on corpus v2.
- Owner decisions needed: (1) the LiveQA re-ranking run above; (2) whether the deleted LiveQA
  training questions may be used as development data (not retrieved); (3) choice, licence and
  download of any local generator before the generation plan can start; (4) clinical review for
  any statement beyond retrieval.
