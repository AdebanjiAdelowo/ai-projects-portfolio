#!/usr/bin/env bash
# One entry point for hosted GPU jobs on Kaggle, Google Colab and Lightning AI.
#
#   bash gpu_jobs/run_job.sh <JOB_ID>                 # short smoke run (default)
#   APPROVED=yes MODE=full bash gpu_jobs/run_job.sh <JOB_ID>
#
# MODE=full refuses to start unless APPROVED=yes: full runs need the owner's
# approval of job, platform, dataset and budget (see gpu_jobs/README.md).
# Outputs go to $OUTPUT_ROOT/<JOB_ID>/<RUN_ID>; rerunning with the same RUN_ID
# resumes from the last checkpoint after a preempted session.
set -euo pipefail
JOB=${1:?usage: run_job.sh <JOB_ID>}
MODE=${MODE:-smoke}
REPO=$(cd "$(dirname "$0")/.." && pwd)

if [ -d /kaggle/working ]; then PLATFORM=kaggle; DEFAULT_OUT=/kaggle/working/runs
elif [ -n "${COLAB_RELEASE_TAG:-}" ] || [ -d /content ]; then PLATFORM=colab
  # Prefer Google Drive (survives runtime resets) when it is mounted.
  if [ -d /content/drive/MyDrive ]; then DEFAULT_OUT=/content/drive/MyDrive/ai-portfolio-runs; else DEFAULT_OUT=/content/runs; fi
elif [ -d /teamspace/studios/this_studio ]; then PLATFORM=lightning; DEFAULT_OUT=/teamspace/studios/this_studio/runs
else PLATFORM=other; DEFAULT_OUT=$REPO/outputs/gpu_runs; fi
OUTPUT_ROOT=${OUTPUT_ROOT:-$DEFAULT_OUT}
DATA=${DATA_ROOT:-$OUTPUT_ROOT/data}
RUN_ID=${RUN_ID:-$(git -C "$REPO" rev-parse --short HEAD)-$MODE}
RUN_DIR=$OUTPUT_ROOT/$JOB/$RUN_ID
mkdir -p "$RUN_DIR" "$DATA"

if [ "$MODE" = full ] && [ "${APPROVED:-}" != yes ]; then
  echo "Refusing MODE=full for $JOB without APPROVED=yes (owner approval of job, platform, data, budget)." >&2
  exit 3
fi
case "$MODE" in smoke|full) ;; *) echo "MODE must be smoke or full" >&2; exit 2 ;; esac

{
  echo "{"
  echo "  \"job\": \"$JOB\", \"mode\": \"$MODE\", \"platform\": \"$PLATFORM\","
  echo "  \"git_sha\": \"$(git -C "$REPO" rev-parse HEAD)\", \"started_utc\": \"$(date -u +%FT%TZ)\","
  echo "  \"gpu\": \"$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1 || echo none)\","
  echo "  \"disk_free\": \"$(df -h "$OUTPUT_ROOT" | awk 'NR==2{print $4}')\""
  echo "}"
} > "$RUN_DIR/run_env.json"
cat "$RUN_DIR/run_env.json"
nvidia-smi >/dev/null 2>&1 || { echo "No NVIDIA GPU visible; choose a GPU runtime." >&2; exit 5; }

req() { python -m pip install -q -r "$REPO/gpu_jobs/requirements/$1.txt"; python -m pip freeze > "$RUN_DIR/pip_freeze.txt"; }
bash "$REPO/gpu_jobs/fetch_data.sh" "$JOB" "$DATA"
smoke() { [ "$MODE" = smoke ]; }

case "$JOB" in
  FIN-01)
    req fin01
    cd "$REPO/01-financial-sentiment-distillation"
    extra=(); smoke && extra=(--epochs 1 --max-train-examples 64 --max-eval-examples 64)
    python scripts/distill.py --phrasebank-zip "$DATA/FinancialPhraseBank-v1.0.zip" \
      --external-csv "$DATA/sent_valid.csv" --output-dir "$RUN_DIR" "${extra[@]}"
    python external_holdout_eval.py --csv "$RUN_DIR/external_paired_predictions.csv" \
      --training-texts "$RUN_DIR/phrasebank_allagree_sentences.txt" --output "$RUN_DIR/external_eval.json"
    python scripts/analyze_fin01.py --run-dir "$RUN_DIR" --output "$RUN_DIR/analysis.json" ;;
  PEFT-07A|PEFT-07B|PEFT-07C)
    export CUDA_VISIBLE_DEVICES=0
    req peft07
    python -c 'import torch; assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name(0), "Expected one visible T4"'
    cd "$REPO/07-lora-qlora-finetuning"
    MODEL=${PEFT_MODEL:-meta-llama/Llama-3.2-1B-Instruct}
    REV=${PEFT_MODEL_REVISION:-9213176726f574b556790deb65791e0c5aa438b6}
    [[ "$REV" =~ ^[0-9a-f]{40}$ ]] || { echo "Use an immutable model revision." >&2; exit 2; }
    python scripts/peft_job.py prepare --csv "$DATA/prompts.csv" \
      --revision 22551c88927cfa077acf46444b07521e8c9d6a22 --output-dir "$RUN_DIR/splits"
    python -c 'import json,sys; assert json.load(open(sys.argv[1]))["counts"] == {"train": 1783, "validation": 255, "test": 509}' "$RUN_DIR/splits/manifest.json"
    case "$JOB" in PEFT-07A) methods=(lora) ;; PEFT-07B) methods=(qlora) ;; *) methods=(lora qlora) ;; esac
    steps=300
    train_extra=()
    eval_extra=()
    if smoke; then
      steps=1
      train_extra=(--warmup-steps 0 --validation-limit 2)
      eval_extra=(--smoke --n-samples 1 --max-new-tokens 8)
    fi
    for method in "${methods[@]}"; do
      python scripts/peft_job.py preflight --method "$method" --gated --min-vram-gb 14 \
        --data-dir "$RUN_DIR/splits" --output "$RUN_DIR/$method/preflight.json"
      python scripts/peft_job.py train --method "$method" --model "$MODEL" --model-revision "$REV" \
        --data-dir "$RUN_DIR/splits" --output-dir "$RUN_DIR/$method" --max-steps "$steps" \
        ${train_extra[@]+"${train_extra[@]}"}
      baseline=()
      if [ "$JOB" = PEFT-07C ] && [ "$method" = qlora ]; then
        baseline=(--baseline "$RUN_DIR/lora/evaluation.json")
      fi
      python scripts/peft_job.py evaluate --method "$method" --model "$MODEL" --model-revision "$REV" \
        --data-dir "$RUN_DIR/splits" --adapter "$RUN_DIR/$method/best" --output "$RUN_DIR/$method/evaluation.json" \
        ${eval_extra[@]+"${eval_extra[@]}"} ${baseline[@]+"${baseline[@]}"}
    done ;;
  SUM-06)
    req sum06
    cd "$REPO/06-llm-evaluation-langsmith"
    # Frozen 500-article sample and pinned revisions; smoke = its first 8 articles.
    # --resume starts fresh without a checkpoint and otherwise continues only a run
    # whose ids, models, revisions, decoding, prompt template and batch size match.
    # ${limit[@]+...} keeps an empty array safe under set -u on bash < 4.4.
    ids=results/cnndm_test_sample_seed0_n500.ids.txt
    limit=(); status=measured; smoke && limit=(--limit 8) && status=smoke_not_evidence
    python scripts/generate_summaries.py --test "$DATA/cnndm_test.parquet" --ids "$ids" ${limit[@]+"${limit[@]}"} \
      --model t5_base=t5-base@a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 \
      --model flan_t5_base=google/flan-t5-base@7bcac572ce56db69c1ea7c8af255c5d7c9672fc2 \
      --model t5_cnndm=flax-community/t5-base-cnn-dm@ca9588f84b0269a7ba9267ebf6f5a4438e459d6e \
      --output "$RUN_DIR/predictions.jsonl" --resume
    python scripts/score_predictions.py --input "$RUN_DIR/predictions.jsonl" --ids "$ids" ${limit[@]+"${limit[@]}"} \
      --status "$status" --output "$RUN_DIR/scores.json" ;;
  MED-05)
    req med05
    cd "$REPO/05-medical-rag-assistant"
    python scripts/dense_liveqa_eval.py --medquad "$DATA/MedQuAD" --liveqa "$DATA/LiveQA_MedicalTask_TREC2017" \
      --qrels-dir "$DATA/liveqa_qrels" --model "${MED_ENCODER:-sentence-transformers/all-MiniLM-L6-v2}" \
      --model-revision "${MED_ENCODER_REVISION:-1110a243fdf4706b3f48f1d95db1a4f5529b4d41}" \
      --output "$RUN_DIR/dense_eval.json" ;;
  DIFF-08)
    req diff08
    cd "$REPO/08-diffusion-lora-product-images"
    CONFIG=${DIFF_CONFIG:?set DIFF_CONFIG to a reviewed YAML pointing at licensed, split data}
    accelerate launch scripts/train.py --config "$CONFIG" ;;
  SEG-09A|SEG-09B)
    echo "$JOB is BLOCKED: Finegrain baselines are measured; BiRefNet compute approval is pending, and optional training is not implemented." >&2; exit 6 ;;
  *) echo "Unknown job $JOB" >&2; exit 2 ;;
esac
echo "Finished $JOB ($MODE). Artifacts: $RUN_DIR"
