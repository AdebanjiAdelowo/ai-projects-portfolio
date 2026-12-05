#!/usr/bin/env bash
# Download the pinned, licence-checked inputs for one GPU job and verify SHA-256.
# Usage: bash gpu_jobs/fetch_data.sh <JOB_ID> <DATA_ROOT>
# Nothing here is committed to git; DIFF-08 and SEG-09 need user-supplied, licensed data.
set -euo pipefail
JOB=${1:?job id}
DATA=${2:?data root}
mkdir -p "$DATA"

fetch() {  # url sha256 destination
  local url=$1 sha=$2 dest=$3
  if [ -f "$dest" ] && echo "$sha  $dest" | sha256sum -c --status 2>/dev/null; then
    echo "ok (cached) $dest"; return
  fi
  curl -fL --retry 3 --max-time 1800 -o "$dest.part" "$url"
  echo "$sha  $dest.part" | sha256sum -c --status || { echo "SHA-256 mismatch for $url" >&2; rm -f "$dest.part"; exit 4; }
  mv "$dest.part" "$dest"; echo "ok $dest"
}

HF=https://huggingface.co/datasets
case "$JOB" in
  FIN-01)
    # Financial PhraseBank v1.0 (CC BY-NC-SA 3.0) and Twitter Financial News Sentiment (MIT)
    fetch "$HF/takala/financial_phrasebank/resolve/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip" \
      0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6 "$DATA/FinancialPhraseBank-v1.0.zip"
    fetch "$HF/zeroshot/twitter-financial-news-sentiment/resolve/ccbe24de388e287beb92dd393a335c376b350ac3/sent_valid.csv" \
      31ea8274c98b52212daa68f2fb962811bf1913c1efe51b99765c8e2311806de6 "$DATA/sent_valid.csv" ;;
  PEFT-07A|PEFT-07B|PEFT-07C)
    # fka/prompts.chat (CC0-1.0); the dataset is edited continuously, so the revision is pinned
    fetch "$HF/fka/prompts.chat/resolve/22551c88927cfa077acf46444b07521e8c9d6a22/prompts.csv" \
      55c509d8d0d620281bc89627da719ee83fd8a660ae4c4da3a9d84e71c0f359fc "$DATA/prompts.csv" ;;
  SUM-06)
    # abisee/cnn_dailymail 3.0.0 test split (articles remain CNN/Daily Mail copyright; research use)
    fetch "$HF/abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/test-00000-of-00001.parquet" \
      04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e "$DATA/cnndm_test.parquet" ;;
  MED-05)
    # MedQuAD and TREC 2017 LiveQA-Med (both CC BY 4.0), pinned commits
    [ -d "$DATA/MedQuAD" ] || git clone -q https://github.com/abachaa/MedQuAD "$DATA/MedQuAD"
    git -C "$DATA/MedQuAD" checkout -q 577bd37b96c02d1833b2c9eed2de9f96964e96cb
    [ -d "$DATA/LiveQA_MedicalTask_TREC2017" ] || git clone -q https://github.com/abachaa/LiveQA_MedicalTask_TREC2017 "$DATA/LiveQA_MedicalTask_TREC2017"
    git -C "$DATA/LiveQA_MedicalTask_TREC2017" checkout -q 725a2d914e9794afbb897ac2006e3b0c6a7834c4
    echo "23d339357e5a10066542cc1e12f458f7002a8a86731369c8f4a8c4e337bf9ba1  $DATA/MedQuAD/QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip" | sha256sum -c --status
    unzip -q -o "$DATA/MedQuAD/QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip" -d "$DATA/liveqa_qrels" ;;
  DIFF-08|SEG-09A|SEG-09B)
    echo "$JOB needs user-supplied, licensed images; nothing to download." ;;
  *) echo "Unknown job $JOB" >&2; exit 2 ;;
esac
